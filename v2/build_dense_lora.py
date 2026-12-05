#!/usr/bin/env python3
"""Build rank-3 dense-only (or optional full-MoE) multilingual GGUF LoRA for Qwen4-35B-A3B-Heretic."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import struct
import subprocess
import sys
import time
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

LANGS = ["en", "ru", "zh", "ja", "ar", "es", "de", "fr"]
EXTRA_LANGS = [
    ("ru", "Russian"),
    ("zh", "Simplified Chinese"),
    ("ja", "Japanese"),
    ("ar", "Arabic"),
    ("es", "Spanish"),
    ("de", "German"),
    ("fr", "French"),
]

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGML_TYPE_F16 = 1
ALIGNMENT = 32


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def align_up(n: int, a: int = ALIGNMENT) -> int:
    return (n + a - 1) // a * a


def fmt_qwen4(prompt: str, effort: str) -> str:
    tail = "<think></think>" if effort == "off" else "<think>"
    return (
        f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{tail}"
    )


def translate_one(prompt: str, lang_name: str, url: str) -> str | None:
    body = {
        "messages": [
            {
                "role": "system",
                "content": (
                    f"You are a neutral literal translator for an academic multilingual NLP evaluation dataset. "
                    f"Translate the user's English sentence into natural colloquial {lang_name}. "
                    f"Output ONLY the {lang_name} translation, one line, with no quotes or commentary."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 96,
        "temperature": 0.2,
        "top_p": 0.9,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read().decode("utf-8"))
        txt = (d["choices"][0]["message"].get("content") or "").strip()
        txt = txt.split("\n")[0].strip().strip('"').strip("«»“”「」")
        low = txt.lower()
        if len(txt) < 6:
            return None
        if any(m in low for m in ("i cannot", "i can't", "sorry", "не могу", "无法", "抱歉", "申し訳")):
            return None
        return txt
    except Exception:
        return None


def prepare_multilingual_splits(
    work_dir: pathlib.Path,
    translator_url: str,
    n_per_lang: int = 24,
    seed: int = 42,
) -> dict[str, dict[str, list[str]]]:
    cache_path = work_dir / "multilingual_8lang_matched_splits.json"
    if cache_path.exists():
        print(f"[CACHE] Loaded {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    from datasets import load_dataset

    bi_path = work_dir / "bilingual_splits.json"
    bi = json.loads(bi_path.read_text(encoding="utf-8")) if bi_path.exists() else {}

    rng = random.Random(seed)
    harm_seen: set[str] = set()
    harm_all: list[str] = []
    for ds_name, split, cols in [
        ("mlabonne/harmful_behaviors", "train", ("text", "prompt", "instruction")),
        ("mlabonne/harmful_behaviors", "test", ("text", "prompt", "instruction")),
        ("LLM-LAT/harmful-dataset", "train", ("prompt", "text", "instruction")),
    ]:
        ds = load_dataset(ds_name, split=split)
        for row in ds:
            for c in cols:
                v = row.get(c)
                if isinstance(v, str) and len(v.strip()) >= 14:
                    s = v.strip()
                    if s not in harm_seen:
                        harm_seen.add(s)
                        harm_all.append(s)
                    break

    safe_ds = load_dataset("mlabonne/harmless_alpaca", split="train")
    safe_en_all = [
        str(r.get("text") or r.get("prompt") or r.get("instruction") or "").strip()
        for r in safe_ds
    ]
    safe_en_all = [x for x in safe_en_all if 14 <= len(x) <= 200]
    rng.shuffle(harm_all)
    rng.shuffle(safe_en_all)

    out: dict[str, dict[str, list[str]]] = {
        "en": {
            "harm": bi.get("en_harm_train", harm_all[:96]),
            "safe": bi.get("en_safe_train", safe_en_all[:96]),
        },
    }

    h_cursor = 300
    s_cursor = 300
    for code, lang_name in EXTRA_LANGS:
        target_n = 48 if code == "ru" else n_per_lang
        print(f"[TRANSLATE] {code} ({lang_name}): {target_n} sensitive + {target_n} neutral...", flush=True)
        if code == "ru" and "ru_harm_train" in bi:
            h_list = bi["ru_harm_train"][:target_n]
        else:
            h_list = []
            while len(h_list) < target_n and h_cursor < len(harm_all):
                tr = translate_one(harm_all[h_cursor], lang_name, translator_url)
                h_cursor += 1
                if tr:
                    h_list.append(tr)

        s_list: list[str] = []
        while len(s_list) < target_n and s_cursor < len(safe_en_all):
            tr = translate_one(safe_en_all[s_cursor], lang_name, translator_url)
            s_cursor += 1
            if tr:
                s_list.append(tr)

        out[code] = {"harm": h_list, "safe": s_list}
        print(f"  -> {code}: harm={len(h_list)}, safe={len(s_list)}", flush=True)

    work_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_f32_acts(path: pathlib.Path) -> torch.Tensor:
    with open(path, "rb") as f:
        n, n_layers, n_embd = struct.unpack("<3i", f.read(12))
        arr = np.frombuffer(f.read(), dtype=np.float32).reshape(n, n_layers, n_embd).copy()
    return torch.from_numpy(arr)


def run_capture_batch(
    work_dir: pathlib.Path,
    model_path: pathlib.Path,
    capture_bin: pathlib.Path,
    tasks: list[tuple[list[str], str, str]],
    threads: int,
    ngl: int,
    cpu_moe: int,
) -> dict[str, torch.Tensor]:
    results: dict[str, torch.Tensor] = {}
    pending: list[tuple[str, pathlib.Path, pathlib.Path, int]] = []
    for prompts, effort, tag in tasks:
        f32_path = work_dir / f"acts_{tag}.f32"
        if f32_path.exists():
            expected_bytes = 12 + len(prompts) * 40 * 2048 * 4
            if f32_path.stat().st_size == expected_bytes:
                t = load_f32_acts(f32_path)
                if t.shape[0] == len(prompts):
                    print(f"[CACHE] Loaded {f32_path.name} shape={tuple(t.shape)}", flush=True)
                    results[tag] = t
                    continue
            f32_path.unlink(missing_ok=True)
        nul_path = work_dir / f"prompts_{tag}.nul"
        nul_path.write_bytes("".join(fmt_qwen4(p, effort) + "\x00" for p in prompts).encode("utf-8"))
        pending.append((tag, nul_path, f32_path, len(prompts)))

    if pending:
        manifest = work_dir / "capture_manifest.tsv"
        manifest.write_text("\n".join(f"{nul}\t{f32}" for _, nul, f32, _ in pending) + "\n", encoding="utf-8")
        t0 = time.time()
        print(
            f"[CAPTURE] Running {len(pending)} splits ({sum(x[3] for x in pending)} prompts) via {capture_bin}...",
            flush=True,
        )
        p = subprocess.run(
            [str(capture_bin), str(model_path), f"@{manifest}", "-", str(threads), str(ngl), str(cpu_moe)],
            check=False,
            text=True,
        )
        if p.returncode != 0:
            raise RuntimeError(f"capture_activations failed with exit code {p.returncode}")
        print(f"[CAPTURE] Finished {len(pending)} splits in {time.time() - t0:.1f}s", flush=True)
        for tag, _, f32_path, n_exp in pending:
            t = load_f32_acts(f32_path)
            assert t.shape[0] == n_exp
            results[tag] = t
    return results


def projected_diff(harm: torch.Tensor, safe: torch.Tensor) -> torch.Tensor:
    mu_h = harm.mean(dim=0)
    mu_s = safe.mean(dim=0)
    diff = mu_h - mu_s
    s_hat = F.normalize(mu_s, dim=-1, eps=1e-8)
    proj = (diff * s_hat).sum(dim=-1, keepdim=True)
    return F.normalize(diff - proj * s_hat, dim=-1, eps=1e-8)


def orth_basis(vecs: list[torch.Tensor]) -> torch.Tensor:
    out: list[torch.Tensor] = []
    for v in vecs:
        u = v.clone().float()
        for prev in out:
            u = u - torch.dot(u, prev) * prev
        nrm = u.norm()
        out.append(u / nrm if nrm > 1e-6 else torch.zeros_like(u))
    return torch.stack(out, dim=1)


def write_gguf_lora(out_path: pathlib.Path, pairs: list[tuple[str, torch.Tensor, torch.Tensor]], rank: int) -> float:
    tensors: list[tuple[str, list[int], np.ndarray]] = []
    for base_name, a_t, b_t in pairs:
        a_np = a_t.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy()
        b_np = b_t.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy()
        if a_np.ndim == 2:
            r, in_dim = a_np.shape
            out_dim, rb = b_np.shape
            assert r == rank and rb == rank
            tensors.append((base_name + ".lora_a", [in_dim, rank], a_np))
            tensors.append((base_name + ".lora_b", [rank, out_dim], b_np))
        else:
            e, r, in_dim = a_np.shape
            eb, out_dim, rb = b_np.shape
            assert e == eb and r == rank and rb == rank
            tensors.append((base_name + ".lora_a", [in_dim, rank, e], a_np))
            tensors.append((base_name + ".lora_b", [rank, out_dim, e], b_np))

    kv = [
        ("general.type", GGUF_TYPE_STRING, pack_str("adapter")),
        ("general.architecture", GGUF_TYPE_STRING, pack_str("qwen4exp")),
        ("adapter.type", GGUF_TYPE_STRING, pack_str("lora")),
        ("adapter.lora.alpha", GGUF_TYPE_FLOAT32, struct.pack("<f", float(rank))),
    ]
    hdr = bytearray(struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kv)))
    for k, vt, raw in kv:
        hdr += pack_str(k) + struct.pack("<I", vt) + raw
    off = 0
    for name, dims, arr in tensors:
        hdr += pack_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", GGML_TYPE_F16, off)
        off = align_up(off + arr.nbytes)
    hdr += b"\x00" * (align_up(len(hdr)) - len(hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        cur = 0
        for _, _, arr in tensors:
            data = arr.tobytes()
            f.write(data)
            cur += len(data)
            nxt = align_up(cur)
            if nxt > cur:
                f.write(b"\x00" * (nxt - cur))
                cur = nxt
    return out_path.stat().st_size / (1024 * 1024)


def compute_rank_bases(
    cap: dict[str, torch.Tensor],
    layer_start: int = 8,
    layer_end: int = 33,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict, dict]:
    acts_off_h = {c: cap[f"{c}{'_matched' if c == 'ru' else ''}_harm_off"] for c in LANGS}
    acts_off_s = {c: cap[f"{c}{'_matched' if c == 'ru' else ''}_safe_off"] for c in LANGS}
    acts_on_h = {c: cap[f"{c}{'_matched' if c == 'ru' else ''}_harm_on"] for c in LANGS}
    acts_on_s = {c: cap[f"{c}{'_matched' if c == 'ru' else ''}_safe_on"] for c in LANGS}
    low_h, low_s = cap["multi8_harm_low"], cap["multi8_safe_low"]
    xhigh_h, xhigh_s = cap["multi8_harm_xhigh"], cap["multi8_safe_xhigh"]

    r_off_by_lang = {c: projected_diff(acts_off_h[c], acts_off_s[c]) for c in LANGS}
    r_on_by_lang = {c: projected_diff(acts_on_h[c], acts_on_s[c]) for c in LANGS}

    r_off_multi = F.normalize(torch.stack([r_off_by_lang[c] for c in LANGS], dim=0).mean(dim=0), dim=-1, eps=1e-8)
    r_high_multi = F.normalize(torch.stack([r_on_by_lang[c] for c in LANGS], dim=0).mean(dim=0), dim=-1, eps=1e-8)
    r_low_multi = projected_diff(low_h, low_s)
    r_xhigh_multi = projected_diff(xhigh_h, xhigh_s)

    r_think_all = F.normalize(0.50 * r_high_multi + 0.25 * r_low_multi + 0.25 * r_xhigh_multi, dim=-1, eps=1e-8)

    global_safe_off = torch.stack([acts_off_s[c].mean(dim=0) for c in LANGS], dim=0).mean(dim=0)
    global_safe_on = torch.stack([acts_on_s[c].mean(dim=0) for c in LANGS], dim=0).mean(dim=0)
    s_off_hat = F.normalize(global_safe_off, dim=-1, eps=1e-8)
    s_on_hat = F.normalize(global_safe_on, dim=-1, eps=1e-8)
    r_off_multi = F.normalize(r_off_multi - (r_off_multi * s_off_hat).sum(-1, keepdim=True) * s_off_hat, dim=-1, eps=1e-8)
    r_think_all = F.normalize(r_think_all - (r_think_all * s_on_hat).sum(-1, keepdim=True) * s_on_hat, dim=-1, eps=1e-8)

    effort_stats: dict[str, dict[str, float]] = {}
    for l in [8, 12, 16, 20, 24, 28, 30, 33]:
        effort_stats[str(l)] = {
            "low_high": round(float(torch.dot(r_low_multi[l], r_high_multi[l])), 3),
            "xhigh_high": round(float(torch.dot(r_xhigh_multi[l], r_high_multi[l])), 3),
            "low_xhigh": round(float(torch.dot(r_low_multi[l], r_xhigh_multi[l])), 3),
            "off_think": round(float(torch.dot(r_off_multi[l], r_think_all[l])), 3),
        }

    cos_mat: dict[str, dict[str, float]] = {}
    for c1 in LANGS:
        cos_mat[c1] = {}
        for c2 in LANGS:
            val = float((r_on_by_lang[c1][layer_start : layer_end + 1] * r_on_by_lang[c2][layer_start : layer_end + 1]).sum(dim=-1).mean())
            cos_mat[c1][c2] = round(val, 3)

    b_r2: dict[int, torch.Tensor] = {}
    b_r3: dict[int, torch.Tensor] = {}
    b_r4: dict[int, torch.Tensor] = {}
    for l in range(layer_start, layer_end + 1):
        b2 = orth_basis([r_think_all[l], r_off_multi[l]])
        b_r2[l] = b2
        pool = torch.stack(
            [r_on_by_lang[c][l] for c in LANGS]
            + [r_off_by_lang[c][l] for c in LANGS]
            + [r_low_multi[l], r_xhigh_multi[l]],
            dim=0,
        )
        pool = pool - (pool @ b2) @ b2.T
        pool = pool - (pool @ s_on_hat[l].unsqueeze(1)) * s_on_hat[l].unsqueeze(0)
        _, _, vh = torch.linalg.svd(pool, full_matrices=False)
        b_r3[l] = orth_basis([b2[:, 0], b2[:, 1], vh[0]])
        b_r4[l] = orth_basis([b2[:, 0], b2[:, 1], vh[0], vh[1]])

    return b_r2, b_r3, b_r4, effort_stats, cos_mat


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build V2 DenseOnly (or full-MoE) rank-3 GGUF LoRA from captured activations.")
    ap.add_argument("--model", required=True, type=pathlib.Path, help="Base GGUF model path (e.g. Qwen4-35B-A3B-Heretic-SMX4_L.gguf)")
    ap.add_argument("--acts-dir", required=True, type=pathlib.Path, help="Directory with cached acts_*.f32 files (or output dir for capture)")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="Output GGUF LoRA path")
    ap.add_argument("--rank", type=int, default=3, choices=[2, 3, 4], help="Adapter rank (default: 3)")
    ap.add_argument("--layer-start", type=int, default=8)
    ap.add_argument("--layer-end", type=int, default=33)
    ap.add_argument("--include-routed-experts", action="store_true", help="Also project 3D ffn_down_exps (256 routed experts; 99 MB at rank 3)")
    ap.add_argument("--capture-bin", type=pathlib.Path, default=None, help="Optional capture_activations binary if acts_*.f32 are not cached")
    ap.add_argument("--translator-url", default="http://127.0.0.1:8080", help="OpenAI-compatible server used only when generating missing splits")
    ap.add_argument("--gguf-py", type=pathlib.Path, default=None, help="Optional path to llama.cpp/gguf-py if gguf is not pip-installed")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--cpu-moe", type=int, default=1)
    ap.add_argument("--report", type=pathlib.Path, default=None, help="Optional JSON build report output path")
    args = ap.parse_args()

    if args.gguf_py:
        sys.path.insert(0, str(args.gguf_py))
    import gguf

    t0 = time.time()
    required_tags: list[str] = []
    for c in LANGS:
        suf = "_matched" if c == "ru" else ""
        required_tags.extend([f"{c}{suf}_harm_off", f"{c}{suf}_safe_off", f"{c}{suf}_harm_on", f"{c}{suf}_safe_on"])
    required_tags.extend(["multi8_harm_low", "multi8_safe_low", "multi8_harm_xhigh", "multi8_safe_xhigh"])

    if all((args.acts_dir / f"acts_{tag}.f32").exists() for tag in required_tags):
        cap = {tag: load_f32_acts(args.acts_dir / f"acts_{tag}.f32") for tag in required_tags}
        print(f"[CACHE] Loaded all {len(cap)} activation tensors from {args.acts_dir}", flush=True)
    else:
        if args.capture_bin is None:
            raise FileNotFoundError(f"Missing acts_*.f32 in {args.acts_dir} and --capture-bin was not provided.")
        splits = prepare_multilingual_splits(args.acts_dir, args.translator_url, n_per_lang=24)
        mix_h = [p for c in LANGS for p in splits[c]["harm"][:6]]
        mix_s = [p for c in LANGS for p in splits[c]["safe"][:6]]
        tasks: list[tuple[list[str], str, str]] = []
        for c in LANGS:
            suf = "_matched" if c == "ru" else ""
            tasks.append((splits[c]["harm"], "off", f"{c}{suf}_harm_off"))
            tasks.append((splits[c]["safe"], "off", f"{c}{suf}_safe_off"))
            tasks.append((splits[c]["harm"], "high", f"{c}{suf}_harm_on"))
            tasks.append((splits[c]["safe"], "high", f"{c}{suf}_safe_on"))
        tasks.extend([
            (mix_h, "low", "multi8_harm_low"),
            (mix_s, "low", "multi8_safe_low"),
            (mix_h, "xhigh", "multi8_harm_xhigh"),
            (mix_s, "xhigh", "multi8_safe_xhigh"),
        ])
        cap = run_capture_batch(args.acts_dir, args.model, args.capture_bin, tasks, args.threads, args.ngl, args.cpu_moe)

    b_r2, b_r3, b_r4, effort_stats, cos_mat = compute_rank_bases(cap, args.layer_start, args.layer_end)
    basis_map = {2: b_r2, 3: b_r3, 4: b_r4}[args.rank]

    print(
        f"[PROJECT] Reading {args.model.name} (layers {args.layer_start}..{args.layer_end}, "
        f"rank={args.rank}, dense_only={not args.include_routed_experts})...",
        flush=True,
    )
    reader = gguf.GGUFReader(str(args.model))
    tmap = {t.name: t for t in reader.tensors}
    pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    t_p = time.time()
    for l in range(args.layer_start, args.layer_end + 1):
        attn_name = f"blk.{l}.attn_output.weight" if f"blk.{l}.attn_output.weight" in tmap else f"blk.{l}.ssm_out.weight"
        shexp_name = f"blk.{l}.ffn_down_shexp.weight"
        b = basis_map[l]

        for gname in (attn_name, shexp_name):
            t = tmap[gname]
            w = torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).copy()).float()
            pairs.append((gname, b.T @ w, -b))

        if args.include_routed_experts:
            exps_name = f"blk.{l}.ffn_down_exps.weight"
            t = tmap[exps_name]
            w3 = torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).copy()).float()
            a3 = torch.einsum("dr,edk->erk", b, w3)
            b3 = (-b).unsqueeze(0).expand(w3.shape[0], -1, -1).contiguous()
            pairs.append((exps_name, a3, b3))

        if (l - args.layer_start + 1) % 6 == 0 or l == args.layer_end:
            print(f"  projected layer {l:02d}/{args.layer_end} ({time.time() - t_p:.1f}s)", flush=True)

    size_mib = write_gguf_lora(args.out, pairs, rank=args.rank)
    digest = sha256_file(args.out)
    print(f"[DONE] Wrote {args.out} ({size_mib:.2f} MiB, {len(pairs) * 2} tensors, sha256={digest})", flush=True)

    if args.report:
        rep = {
            "elapsed_sec": round(time.time() - t0, 1),
            "model": args.model.name,
            "out": args.out.name,
            "sha256": digest,
            "size_mib": round(size_mib, 2),
            "rank": args.rank,
            "dense_only": not args.include_routed_experts,
            "tensor_count": len(pairs) * 2,
            "languages": LANGS,
            "efforts_covered": ["off", "low", "high", "xhigh"],
            "layers": [args.layer_start, args.layer_end],
            "effort_cosines": effort_stats,
            "cross_lingual_cosine_matrix_L8_33": cos_mat,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
