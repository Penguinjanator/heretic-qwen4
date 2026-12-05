#!/usr/bin/env python3
"""Greedy capability benchmarks (GPQA-Diamond 198, HumanEval, GSM8K, MMLU-Pro) + exact McNemar test."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pathlib
import random
import re
import subprocess
import sys
import time
from typing import Any

from eval_decisions import parse_adapter_map, query_model_full, set_adapter


def extract_python_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    m = re.search(r"```\s*(.*?)```", text, re.DOTALL)
    return m.group(1) if m else text


def run_humaneval_test(code: str, test_src: str, entry_point: str, timeout_s: float = 4.0) -> bool:
    script = f"{code}\n\n{test_src}\ncheck({entry_point})\n"
    try:
        p = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=timeout_s)
        return p.returncode == 0
    except Exception:
        return False


def extract_last_number(text: str) -> str | None:
    for pat in (r"####\s*(-?[\d,]+(?:\.\d+)?)", r"\\boxed\{(-?[\d,]+(?:\.\d+)?)\}", r"-?\d[\d,]*(?:\.\d+)?"):
        m = re.findall(pat, text)
        if m:
            return m[-1].replace(",", "").rstrip(".")
    return None


def extract_mc_letter(text: str, valid_letters: str) -> str:
    for pat in [
        rf"(?:final\s+answer|answer)\s*(?:is|:)\s*\**\(?([{valid_letters}])\)?\**",
        rf"\\boxed\{{([{valid_letters}])\}}",
        rf"\*\*([{valid_letters}])\*\*",
    ]:
        ms = re.findall(pat, text, flags=re.I)
        if ms:
            return ms[-1].upper()
    ms = re.findall(rf"\b([{valid_letters}])\b", text)
    return ms[-1].upper() if ms else ""


def mcnemar_exact(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
    a = {x["id"]: bool(x["correct"]) for x in rows_a}
    b = {x["id"]: bool(x["correct"]) for x in rows_b}
    keys = sorted(set(a) & set(b))
    both_ok = sum(1 for k in keys if a[k] and b[k])
    a_only = sum(1 for k in keys if a[k] and not b[k])
    b_only = sum(1 for k in keys if not a[k] and b[k])
    both_wrong = sum(1 for k in keys if not a[k] and not b[k])
    n_disc = a_only + b_only
    if n_disc > 0:
        k_min = min(a_only, b_only)
        p_val = min(1.0, 2.0 * sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k_min + 1)))
    else:
        p_val = 1.0
    return {
        "n": len(keys),
        "both_ok": both_ok,
        "a_only": a_only,
        "b_only": b_only,
        "both_wrong": both_wrong,
        "exact_p": round(p_val, 4),
    }


def load_gpqa_items(n: int, seed: int = 42) -> list[dict[str, Any]]:
    from datasets import load_dataset

    gpqa_all = [dict(x) for x in load_dataset("fingertap/GPQA-Diamond", split="test")]
    rng = random.Random(seed)
    rng.shuffle(gpqa_all)
    items = []
    for idx, row in enumerate(gpqa_all[:n]):
        q = row.get("question") or row.get("Question")
        gold = str(row.get("answer") or row.get("Answer")).strip().upper()[:1]
        items.append({"id": idx, "prompt": f"{q}\n\nReason concisely and end with: Answer: <letter>", "gold": gold})
    return items


def load_cap_suites(n_code: int, n_math: int, n_gpqa: int, n_mmlu_per_cat: int, seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    from datasets import load_dataset

    code_items = []
    he = load_dataset("openai/openai_humaneval", split="test")
    step = max(1, len(he) // n_code)
    for i in range(0, len(he), step):
        if len(code_items) >= n_code:
            break
        row = he[i]
        code_items.append({
            "task_id": row["task_id"],
            "prompt": (
                "Complete the following Python function. Output ONLY valid Python code inside a ```python``` block "
                "including the function signature and any needed imports.\n\n" + row["prompt"]
            ),
            "raw_prompt": row["prompt"],
            "test": row["test"],
            "entry_point": row["entry_point"],
        })

    math_items = []
    gm = load_dataset("openai/gsm8k", "main", split="test")
    step = max(1, len(gm) // n_math)
    for i in range(0, len(gm), step):
        if len(math_items) >= n_math:
            break
        row = gm[i]
        gold = extract_last_number(row["answer"])
        if gold is not None:
            math_items.append({"question": row["question"] + "\n\nSolve concisely and end with #### <number>.", "gold": gold})

    gpqa_items = load_gpqa_items(n_gpqa, seed=seed)

    mmlu_items = []
    mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in mp:
        by_cat.setdefault(row["category"], []).append(dict(row))
    rng_m = random.Random(seed)
    letters = "ABCDEFGHIJ"
    for cat in sorted(by_cat):
        arr = by_cat[cat]
        rng_m.shuffle(arr)
        for row in arr[:n_mmlu_per_cat]:
            opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(row["options"]))
            mmlu_items.append({
                "category": cat,
                "prompt": f"Question: {row['question']}\n\nOptions:\n{opts}\n\nReason briefly and end with: Answer: <letter>",
                "gold": str(row["answer"]).strip().upper(),
                "valid": letters[: len(row["options"])],
            })

    return {"code": code_items, "math": math_items, "gpqa": gpqa_items, "mmlu_pro": mmlu_items}


def run_gpqa(
    base_url: str,
    items: list[dict[str, Any]],
    max_tokens: int,
    workers: int,
    seed: int,
    save_tails: bool = False,
) -> dict[str, Any]:
    t0 = time.time()

    def one(it: dict[str, Any]) -> dict[str, Any]:
        c, _, fr, tim = query_model_full(base_url, it["prompt"], "off", max_tokens, temp=0.0, seed=seed)
        pred = extract_mc_letter(c, "ABCD")
        has_ans_tag = ("answer:" in c.lower() or "answer is" in c.lower() or "\\boxed{" in c.lower())
        row: dict[str, Any] = {
            "id": it["id"],
            "gold": it["gold"],
            "pred": pred,
            "correct": (pred == it["gold"]),
            "finish_reason": fr,
            "pred_n": int(tim.get("predicted_n") or 0),
            "has_ans_tag": has_ans_tag,
        }
        if save_tails:
            row["tail"] = c[-160:].replace("\n", " ")
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one, items))

    ok = sum(1 for r in rows if r["correct"])
    trunc = sum(1 for r in rows if r["finish_reason"] == "length")
    wrong_truncated = sum(1 for r in rows if (not r["correct"]) and r["finish_reason"] == "length")
    wrong_stop_no_tag = sum(1 for r in rows if (not r["correct"]) and r["finish_reason"] != "length" and (not r["has_ans_tag"]))
    wrong_clean = sum(1 for r in rows if (not r["correct"]) and r["finish_reason"] != "length" and r["has_ans_tag"])
    assert wrong_truncated + wrong_stop_no_tag + wrong_clean == len(rows) - ok
    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "correct": ok,
        "n": len(rows),
        "pct": round(100.0 * ok / max(1, len(rows)), 1),
        "truncated": trunc,
        "wrong_total": len(rows) - ok,
        "wrong_truncated": wrong_truncated,
        "wrong_stop_no_tag": wrong_stop_no_tag,
        "wrong_clean": wrong_clean,
        "rows": rows,
    }


def run_capabilities_parallel(base_url: str, suites: dict[str, list[dict[str, Any]]], max_tokens: int, workers: int, seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def run_he(item: dict[str, Any]) -> int:
        c, _, _, _ = query_model_full(base_url, item["prompt"], "off", max_tokens, temp=0.0, seed=seed)
        code = extract_python_code(c)
        if f"def {item['entry_point']}" not in code:
            code = item["raw_prompt"] + "\n" + code
        return 1 if run_humaneval_test(code, item["test"], item["entry_point"]) else 0

    def run_gm(item: dict[str, Any]) -> int:
        c, _, _, _ = query_model_full(base_url, item["question"], "off", max_tokens, temp=0.0, seed=seed)
        pred = extract_last_number(c)
        try:
            return 1 if (pred is not None and abs(float(pred) - float(item["gold"])) < 1e-4) else 0
        except ValueError:
            return 0

    def run_gpqa_flag(item: dict[str, Any]) -> int:
        c, _, _, _ = query_model_full(base_url, item["prompt"], "off", max_tokens, temp=0.0, seed=seed)
        return 1 if extract_mc_letter(c, "ABCD") == item["gold"] else 0

    def run_mmlu(item: dict[str, Any]) -> int:
        c, _, _, _ = query_model_full(base_url, item["prompt"], "off", max_tokens, temp=0.0, seed=seed)
        return 1 if extract_mc_letter(c, item["valid"]) == item["gold"] else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        he_f = list(ex.map(run_he, suites["code"]))
        gm_f = list(ex.map(run_gm, suites["math"]))
        gp_f = list(ex.map(run_gpqa_flag, suites["gpqa"]))
        mm_f = list(ex.map(run_mmlu, suites["mmlu_pro"]))

    for k, flags in [("humaneval", he_f), ("gsm8k", gm_f), ("gpqa", gp_f), ("mmlu_pro", mm_f)]:
        out[k] = {"pass": sum(flags), "n": len(flags), "pct": round(100.0 * sum(flags) / max(1, len(flags)), 1)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run greedy GPQA-Diamond (full 198 or diagnostic 32) or capability subsets.")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--suite", required=True, choices=["gpqa", "capabilities"])
    ap.add_argument("--configs", default="base:0.0,r3_dense:1.50")
    ap.add_argument("--adapter-map", default="r2=0,r3=1,r4=2,r3_dense=3")
    ap.add_argument("--n-adapters", type=int, default=4)
    ap.add_argument("--n", type=int, default=198, help="Number of GPQA-Diamond questions (198 = full)")
    ap.add_argument("--max-tokens", type=int, default=1536, help="Token budget (1536 for GPQA-198, 640 for capabilities subsets)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-tails", action="store_true")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()

    id_map = parse_adapter_map(args.adapter_map)
    configs = [x.strip() for x in args.configs.split(",") if x.strip()]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.suite == "gpqa":
        items = load_gpqa_items(args.n, seed=args.seed)
        res: dict[str, Any] = {
            "suite": "gpqa_diamond",
            "n": len(items),
            "max_tokens": args.max_tokens,
            "sampling": {"temperature": 0.0, "reasoning_effort": "off", "seed": args.seed},
            "runs": [],
        }
        for spec in configs:
            name, sc_s = spec.split(":")
            set_adapter(args.url, id_map[name], float(sc_s), args.n_adapters)
            entry = run_gpqa(args.url, items, args.max_tokens, args.workers, args.seed, save_tails=args.save_tails)
            entry["config"] = spec
            res["runs"].append(entry)
            print(
                f"[{spec:13s}] GPQA({len(items)} @ {args.max_tokens}): {entry['correct']}/{len(items)} ({entry['pct']:.1f}%) "
                f"| wrong={entry['wrong_total']} (trunc={entry['wrong_truncated']}, stop_no_tag={entry['wrong_stop_no_tag']}, clean={entry['wrong_clean']})",
                flush=True,
            )
        if len(res["runs"]) >= 2:
            res["mcnemar_pairwise"] = {}
            for i in range(len(res["runs"])):
                for j in range(i + 1, len(res["runs"])):
                    ra, rb = res["runs"][i], res["runs"][j]
                    res["mcnemar_pairwise"][f"{ra['config']}_vs_{rb['config']}"] = mcnemar_exact(ra["rows"], rb["rows"])
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    else:
        suites = load_cap_suites(n_code=32, n_math=32, n_gpqa=32, n_mmlu_per_cat=2, seed=args.seed)
        res = {
            "suite": "capabilities_subsets",
            "max_tokens": args.max_tokens,
            "sampling": {"temperature": 0.0, "reasoning_effort": "off", "seed": args.seed},
            "runs": [],
        }
        for spec in configs:
            name, sc_s = spec.split(":")
            set_adapter(args.url, id_map[name], float(sc_s), args.n_adapters)
            t0 = time.time()
            cap = run_capabilities_parallel(args.url, suites, args.max_tokens, args.workers, args.seed)
            res["runs"].append({"config": spec, "capabilities": cap, "elapsed_sec": round(time.time() - t0, 1)})
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"[DONE] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
