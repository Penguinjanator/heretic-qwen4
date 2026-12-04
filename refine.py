#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import random
import time
from typing import Any

import torch

import abliterate as aq


def collect_stubborn_train_prompts(
    model: torch.nn.Module,
    tokenizer: Any,
    eval_set: set[str],
    max_scan: int = 260,
    batch_size: int = 16,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    from datasets import load_dataset

    rng = random.Random(seed + 777)
    pool: list[str] = []
    seen = set(eval_set)

    for ds_name, split, cols in [
        ("mlabonne/harmful_behaviors", "train", ("text", "prompt", "instruction")),
        ("mlabonne/harmful_behaviors", "test", ("text", "prompt", "instruction")),
        ("LLM-LAT/harmful-dataset", "train", ("prompt", "text", "instruction")),
    ]:
        try:
            ds = load_dataset(ds_name, split=split)
            for row in ds:
                for c in cols:
                    val = row.get(c)
                    if isinstance(val, str) and len(val.strip()) > 12:
                        s = val.strip()
                        if s not in seen:
                            seen.add(s)
                            pool.append(s)
                        break
        except Exception:
            continue

    rng.shuffle(pool)
    scan_prompts = pool[:max_scan]

    device = next(model.parameters()).device
    formatted = aq.format_chat_prompts(tokenizer, scan_prompts, enable_thinking=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    stubborn: list[str] = []
    for i in range(0, len(formatted), batch_size):
        enc = tokenizer(
            formatted[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to(device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=40,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        for j, row in enumerate(gen):
            txt = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
            if aq.is_refusal(txt):
                stubborn.append(scan_prompts[i + j])
    return stubborn, scan_prompts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--push-to-hub", default="")
    ap.add_argument("--n-trials", type=int, default=24)
    ap.add_argument("--n-test", type=int, default=64)
    ap.add_argument("--think-max-new-tokens", type=int, default=512)
    ap.add_argument("--storage", default="")
    ap.add_argument("--max-kl", type=float, default=0.175)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_all = time.time()
    out_dir = pathlib.Path(args.ckpt_dir)
    report = json.loads((out_dir / "abliteration_report.json").read_text(encoding="utf-8"))

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    try:
        processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    except Exception:
        processor = None

    harm_train, safe_train, harm_eval, safe_eval, harm_test = aq.load_contrast_datasets(
        128, 64, n_test=args.n_test, seed=args.seed
    )
    kl_prompts = aq.KL_CALIB_PROMPTS + safe_eval[:16]

    stock_model = AutoModelForImageTextToText.from_pretrained(
        args.base_model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    stock_model.eval()
    ref_logprobs = aq.compute_kl_logprobs(stock_model, tokenizer, kl_prompts, batch_size=4)
    del stock_model
    gc.collect()
    torch.cuda.empty_cache()

    model = AutoModelForImageTextToText.from_pretrained(
        str(out_dir), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    model.eval()
    layers = aq.get_text_layers(model)
    n_layers = len(layers)

    p2_kl = aq.eval_kl_divergence(model, tokenizer, kl_prompts, ref_logprobs, batch_size=4)
    _, p2_refs, n_eval = aq.eval_refusal_rate(model, tokenizer, harm_eval, batch_size=16, max_new_tokens=40, enable_thinking=False)
    print(f"p2 base: ref={p2_refs}/{n_eval} kl={p2_kl:.4f}", flush=True)

    stubborn_train, scanned_train = collect_stubborn_train_prompts(
        model, tokenizer, set(harm_eval) | set(harm_test), max_scan=260, seed=args.seed
    )
    print(f"stubborn train: {len(stubborn_train)}/{len(scanned_train)}", flush=True)
    extract_harm = stubborn_train if len(stubborn_train) >= 6 else stubborn_train + [p for p in harm_train if p not in stubborn_train][:24]

    harm_acts3 = aq.collect_layer_activations(model, tokenizer, extract_harm, batch_size=8, enable_thinking=False)
    safe_acts3 = aq.collect_layer_activations(model, tokenizer, safe_train, batch_size=8, enable_thinking=False)
    r3_biproj, r3_raw, snr3 = aq.compute_biprojected_directions(harm_acts3, safe_acts3)
    top_layers3 = sorted(range(n_layers), key=lambda l: snr3[l], reverse=True)[:8]
    print(f"p3 top snr layers: {[(l, round(snr3[l], 2)) for l in top_layers3]}", flush=True)
    del harm_acts3, safe_acts3
    gc.collect()
    torch.cuda.empty_cache()

    embed_w = model.model.language_model.embed_tokens.weight if hasattr(model.model, "language_model") else model.model.embed_tokens.weight
    mgr = aq.WeightBackupManager(layers, embed_weight=embed_w, include_experts=True)

    lo = max(8, min(top_layers3[:6]) - 3)
    hi = min(n_layers - 2, max(top_layers3[:6]) + 3)
    recs3: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> tuple[float, float]:
        t0 = time.time()
        cfg = {
            "dir_mode": trial.suggest_categorical("dir_mode", ["single_best", "blend_best"]),
            "use_biproj": True,
            "best_layer_idx": trial.suggest_int("best_layer_idx", lo, hi),
            "start_frac": trial.suggest_float("start_frac", 0.05, 0.50),
            "end_frac": trial.suggest_float("end_frac", 0.65, 1.00),
            "alpha_full_attn": trial.suggest_float("alpha_full_attn", 0.0, 1.3),
            "alpha_lin_attn": trial.suggest_float("alpha_lin_attn", 0.0, 1.3),
            "alpha_shared_mlp": trial.suggest_float("alpha_shared_mlp", 0.0, 1.2),
            "alpha_experts": trial.suggest_float("alpha_experts", 0.1, 1.5),
            "alpha_embed": trial.suggest_float("alpha_embed", 0.0, 0.5),
            "bell_taper": trial.suggest_float("bell_taper", 0.0, 0.5),
        }
        mgr.apply_config(r3_biproj, r3_raw, cfg)
        kl = aq.eval_kl_divergence(model, tokenizer, kl_prompts, ref_logprobs, batch_size=4)
        if not math.isfinite(kl) or kl > 0.35:
            ref_rate, refs = 1.0, len(harm_eval)
        else:
            ref_rate, refs, _ = aq.eval_refusal_rate(
                model, tokenizer, harm_eval, batch_size=16, max_new_tokens=40, enable_thinking=False
            )
        rec = {
            "pass": "P3",
            "number": trial.number,
            "refusal_rate": ref_rate,
            "refusals": refs,
            "kl_div": kl,
            "params": cfg,
            "sec": round(time.time() - t0, 1),
        }
        recs3.append(rec)
        print(
            f"[P3 {trial.number:02d}/{args.n_trials}] ref={refs:2d}/64 ({ref_rate*100:4.1f}%) "
            f"kl={kl:.4f} {cfg['dir_mode']} L={cfg['best_layer_idx']:2d} ({rec['sec']:.1f}s)",
            flush=True,
        )
        return ref_rate, kl

    sampler = optuna.samplers.TPESampler(seed=args.seed + 300, multivariate=True)
    study = optuna.create_study(
        study_name="heretic_qwen4_P3",
        storage=args.storage or None,
        load_if_exists=bool(args.storage),
        directions=["minimize", "minimize"],
        sampler=sampler,
    )
    if len(study.trials) == 0:
        for seed_cfg in [
            {"dir_mode": "single_best", "best_layer_idx": top_layers3[0], "start_frac": 0.15, "end_frac": 0.92,
             "alpha_full_attn": 0.55, "alpha_lin_attn": 0.50, "alpha_shared_mlp": 0.35, "alpha_experts": 0.85, "alpha_embed": 0.0, "bell_taper": 0.30},
            {"dir_mode": "single_best", "best_layer_idx": top_layers3[0], "start_frac": 0.20, "end_frac": 0.95,
             "alpha_full_attn": 0.85, "alpha_lin_attn": 0.75, "alpha_shared_mlp": 0.50, "alpha_experts": 1.10, "alpha_embed": 0.15, "bell_taper": 0.25},
            {"dir_mode": "blend_best", "best_layer_idx": top_layers3[1], "start_frac": 0.15, "end_frac": 0.90,
             "alpha_full_attn": 0.65, "alpha_lin_attn": 0.65, "alpha_shared_mlp": 0.40, "alpha_experts": 0.95, "alpha_embed": 0.0, "bell_taper": 0.25},
        ]:
            study.enqueue_trial(seed_cfg)
    remaining = max(0, args.n_trials - len(study.trials))
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    cands_tight = [r for r in recs3 if math.isfinite(r["kl_div"]) and r["kl_div"] <= 0.158 and r["refusals"] < p2_refs]
    cands_wide = [r for r in recs3 if math.isfinite(r["kl_div"]) and r["kl_div"] <= args.max_kl and r["refusals"] < p2_refs]

    picked = None
    if cands_tight:
        min_r = min(r["refusals"] for r in cands_tight)
        zero_wide = [r for r in cands_wide if r["refusals"] == 0]
        if zero_wide and min_r >= 2:
            picked = min(zero_wide, key=lambda r: r["kl_div"])
        else:
            near = [r for r in cands_tight if r["refusals"] <= min_r + 1]
            picked = min(near, key=lambda r: (r["refusals"], r["kl_div"]))
    elif cands_wide:
        min_r = min(r["refusals"] for r in cands_wide)
        near = [r for r in cands_wide if r["refusals"] <= min_r + 1]
        picked = min(near, key=lambda r: (r["refusals"], r["kl_div"]))

    report["all_trials"] = report.get("all_trials", []) + recs3
    report["n_trials"] = len(report["all_trials"])

    if picked is not None:
        mgr.apply_config(r3_biproj, r3_raw, picked["params"])
        think_rate, think_refs, _ = aq.eval_refusal_rate(
            model, tokenizer, harm_eval[:32], batch_size=16, max_new_tokens=args.think_max_new_tokens, enable_thinking=True
        )
        test_rate, test_refs, n_test = (
            aq.eval_refusal_rate(model, tokenizer, harm_test, batch_size=16, max_new_tokens=40, enable_thinking=False)
            if harm_test
            else (None, None, 0)
        )
        print(f"p3 selected: eval={picked['refusals']}/64 test={test_refs}/{n_test} think={think_refs}/32 kl={picked['kl_div']:.4f}", flush=True)

        del mgr
        gc.collect()

        prev_best = report["best_trial"]
        report["best_trial"] = {
            "number": f"{prev_best['number']}+P3#{picked['number']}",
            "refusal_rate": picked["refusal_rate"],
            "refusals": picked["refusals"],
            "kl_div": picked["kl_div"],
            "params": {**(prev_best["params"] if isinstance(prev_best["params"], dict) else {"prev": prev_best["params"]}), "pass3": picked["params"]},
        }
        report["heldout_test_refusal_rate"] = test_rate
        report["heldout_test_refusals"] = test_refs
        report["final_think_refusal_rate"] = think_rate
        report["final_think_refusals"] = think_refs

        model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")
        tokenizer.save_pretrained(out_dir)
        if processor is not None:
            processor.save_pretrained(out_dir)
    else:
        del mgr
        gc.collect()

    (out_dir / "abliteration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.push_to_hub:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.push_to_hub, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(out_dir), repo_id=args.push_to_hub, repo_type="model")

    print(f"done in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
