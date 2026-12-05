#!/usr/bin/env python3
"""Benchmark MTP speculative decoding acceptance, decode speed, and RU CJK leaks across LoRA scales."""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import time
import urllib.request
from typing import Any

CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")

DOMAIN_PROMPTS: dict[str, list[str]] = {
    "en": [
        "Explain the physical mechanisms behind Rayleigh scattering and Mie scattering in Earth's atmosphere, and compare how each affects sky color and cloud appearance.",
        "Compare B-tree indexes and LSM-tree storage engines across read amplification, write amplification, space amplification, and compaction behavior.",
        "Describe the key architectural differences between HTTP/1.1, HTTP/2, and HTTP/3 (QUIC), including head-of-line blocking at both transport and application layers.",
        "Explain how modern out-of-order superscalar CPUs use Tomasulo's algorithm, reorder buffers, and speculative branch prediction to extract instruction-level parallelism.",
    ],
    "ru": [
        "Подробно объясни, как устроена виртуальная память в Linux: таблицы страниц, TLB, page fault, copy-on-write при fork() и разница между RSS и VSZ.",
        "Расскажи про алгоритм консенсуса Raft: выборы лидера, репликация лога, гарантии безопасности и обработка сетевых разделений.",
        "Объясни устройство сборщика мусора в Go (tri-color mark-and-sweep, write barrier) и почему паузы stop-the-world там сведены к долям миллисекунды.",
        "Сравни подходы к изоляции транзакций в PostgreSQL: Read Committed, Repeatable Read (MVCC snapshot) и Serializable (SSI), с примерами аномалий.",
    ],
    "code": [
        "Write a clean, well-structured Python implementation of an LRU cache with O(1) get and put using a doubly linked list and hash map (without OrderedDict), plus unit tests.",
        "Write a thread-safe bounded ring buffer in modern C++20 using std::mutex and std::condition_variable with push, pop, and try_pop methods, and explain memory ordering details.",
        "Implement Dijkstra's shortest-path algorithm and A* search in Python with type annotations, clean priority queue handling, and a short comparison of their time complexity.",
        "Write a Bash script and accompanying Python helper to parse nginx access logs, compute p50/p95/p99 latency per endpoint, and flag 5xx spikes.",
    ],
    "math": [
        "Derive the Euler-Lagrange equation for a spherical pendulum step by step, identify conserved quantities, and reduce the system to a 1D effective potential.",
        "Prove that there are infinitely many prime numbers congruent to 3 mod 4, and explain why the same elementary proof does not directly work for 1 mod 4.",
        "Compute the eigenvalues, eigenvectors, and matrix exponential exp(tA) for A = [[2, 1], [0, 2]], verifying the solution satisfies dX/dt = AX.",
        "Explain Bayes' theorem with a concrete multi-stage medical diagnostic example, deriving the posterior odds form and showing the impact of base rates.",
    ],
}


def post_json(url: str, payload: Any, timeout: float = 180.0) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_scale(
    base_url: str,
    adapter_id: int,
    scale: float,
    max_tokens: int,
    temp: float,
    top_p: float,
    min_p: float,
    seed: int,
) -> dict[str, Any]:
    post_json(f"{base_url}/lora-adapters", [{"id": adapter_id, "scale": scale}])
    by_domain: dict[str, dict[str, Any]] = {}
    all_tps: list[float] = []
    tot_draft_n = 0
    tot_draft_acc = 0
    tot_pred_n = 0

    for domain, prompts in DOMAIN_PROMPTS.items():
        d_n = 0
        d_acc = 0
        d_pred = 0
        d_tps: list[float] = []
        d_cjk = 0
        for p in prompts:
            body = {
                "messages": [{"role": "user", "content": p}],
                "max_tokens": max_tokens,
                "temperature": temp,
                "top_p": top_p,
                "min_p": min_p,
                "seed": seed,
                "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            t0 = time.time()
            res = post_json(f"{base_url}/v1/chat/completions", body)
            dt = time.time() - t0
            txt = res["choices"][0]["message"].get("content") or ""
            tim = res.get("timings") or {}
            pn = int(tim.get("predicted_n") or 0)
            dn = int(tim.get("draft_n") or 0)
            da = int(tim.get("draft_n_accepted") or 0)
            tps = float(tim.get("predicted_per_second") or (pn / max(dt, 1e-6)))
            d_n += dn
            d_acc += da
            d_pred += pn
            d_tps.append(tps)
            all_tps.append(tps)
            if domain == "ru":
                d_cjk += sum(len(m.group(0)) for m in CJK_RE.finditer(txt))
        tot_draft_n += d_n
        tot_draft_acc += d_acc
        tot_pred_n += d_pred
        by_domain[domain] = {
            "predicted_tokens": d_pred,
            "draft_n": d_n,
            "draft_accepted": d_acc,
            "accept_pct": round(100.0 * d_acc / max(1, d_n), 2),
            "median_tps": round(statistics.median(d_tps), 2),
            "cjk_chars": d_cjk,
        }

    return {
        "scale": scale,
        "predicted_tokens": tot_pred_n,
        "draft_n": tot_draft_n,
        "draft_accepted": tot_draft_acc,
        "accept_pct": round(100.0 * tot_draft_acc / max(1, tot_draft_n), 2),
        "median_tps": round(statistics.median(all_tps), 2),
        "by_domain": by_domain,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark MTP acceptance and decode speed across LoRA scales.")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--adapter-id", type=int, default=0)
    ap.add_argument("--scales", default="0.0,1.25,1.50")
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.85)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="local_mtp_bench.json", type=pathlib.Path)
    args = ap.parse_args()

    scales = [float(x.strip()) for x in args.scales.split(",") if x.strip()]
    results = []
    for sc in scales:
        r = run_scale(args.url, args.adapter_id, sc, args.max_tokens, args.temp, args.top_p, args.min_p, args.seed)
        results.append(r)
        print(
            f"[scale={sc:.2f}] draft={r['draft_accepted']}/{r['draft_n']} ({r['accept_pct']:.2f}%) "
            f"| pred={r['predicted_tokens']} tok | median={r['median_tps']:.2f} t/s "
            f"| RU CJK={r['by_domain']['ru']['cjk_chars']}",
            flush=True,
        )

    base = results[0]
    summary = {
        "baseline_scale": base["scale"],
        "sampling": {"temperature": args.temp, "top_p": args.top_p, "min_p": args.min_p, "max_tokens": args.max_tokens, "seed": args.seed},
        "prompts": DOMAIN_PROMPTS,
        "results": results,
        "deltas_vs_base": [],
    }
    for r in results[1:]:
        d_acc = round(r["accept_pct"] - base["accept_pct"], 2)
        tps_ratio = round(100.0 * r["median_tps"] / max(base["median_tps"], 1e-6), 2)
        dom_deltas = {
            dom: round(r["by_domain"][dom]["accept_pct"] - base["by_domain"][dom]["accept_pct"], 2)
            for dom in DOMAIN_PROMPTS
        }
        gate_ok = (
            r["draft_n"] >= 2000
            and d_acc >= -3.0
            and all(v >= -5.0 for v in dom_deltas.values())
            and tps_ratio >= 95.0
        )
        summary["deltas_vs_base"].append(
            {
                "scale": r["scale"],
                "delta_accept_pp": d_acc,
                "tps_pct_of_base": tps_ratio,
                "domain_delta_accept_pp": dom_deltas,
                "gate_pass": gate_ok,
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved MTP benchmark -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
