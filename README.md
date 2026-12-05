# heretic-qwen4

> *In memory of Philipp Emanuel Weidmann ([p-e-w](https://github.com/p-e-w)) — creator of [Heretic](https://github.com/p-e-w/heretic), DRY, and XTC.*
> *"In times like these, one should be proud to be labeled a heretic."*

Norm-preserving biprojected abliteration with multi-objective Optuna TPE optimization (`V1`) plus multilingual dense-only GGUF LoRA refinement and evaluation suite (`v2/`) for `qwen4_moe` (`Qwen/Qwen4-35B-A3B`).

Since the original `p-e-w/heretic` repository was archived prior to Qwen 4's release, this repo implements Heretic's Pareto optimization (minimizing refusals and KL divergence against the stock model) natively for Qwen 4's hybrid architecture.

## Released Checkpoints & Data
- **BF16 (V1):** [synthetic0x/Qwen4-35B-A3B-Heretic](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic)
- **GGUF + V2 DenseOnly LoRA (`1.30 MiB`):** [synthetic0x/Qwen4-35B-A3B-Heretic-GGUF](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF)
- **Evaluation JSONs, Activations & Manifest:** [`eval/v2/`](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF/tree/main/eval/v2)

## Repository Layout
- `abliterate.py`, `refine.py`: V1 BF16 multi-pass Pareto abliteration scripts.
- [`v2/`](v2/README.md): V2 C++ activation extractor (`capture_activations.cpp`), dense-only rank-3 GGUF LoRA builder (`build_dense_lora.py`), Stock vs Heretic multilingual `<think>` geometry analyzer (`analyze_geometry.py`), Decisions-API and benchmark evaluators (`eval_decisions.py`, `eval_benchmarks.py`, `bench_mtp.py`), and provenance aggregator (`aggregate_results.py`).

## Qwen 4 Architecture Details
- **V1 BF16 activation extraction:** hooks `attn_hyper_connection` output `[0]` (`mixed_input`, 2048-dim) across all 40 decoder layers instead of raw 8192-dim 4-stream hyper-connection states.
- **V2 GGUF activation extraction (`v2/capture_activations.cpp`):** hooks `l_last-{layer}` in `llama.cpp` and averages across the 4 hyper-connection streams.
- **Target projections:**
  - **V1 (norm-preserving BF16):** `self_attn.o_proj` (10 Qwen Sparse Attention layers), `linear_attn.out_proj` (30 Gated DeltaNet layers), `mlp.shared_expert.down_proj`, `mlp.experts.down_proj` (256 routed MoE experts), optional `embed_tokens`.
  - **V2 (`Qwen4-35B-A3B-Heretic-V2-DenseOnly.gguf`, `1.30 MiB`):** dense trunk projections only (`attn_output` / `ssm_out` + `ffn_down_shexp`, layers `8..33`, rank 3) — all 256 routed MoE experts excluded.
- **Untouched:** 20.5B PLE n-gram table (`layers[1].ple`), vision encoder (`model.visual`), `lm_head`, and `mtp` heads.

## Usage (V1 BF16)

Install dependencies (requires `transformers` with `qwen4_moe` support):

```bash
pip install -r requirements.txt
pip install git+https://github.com/huggingface/transformers.git
```

Pass 1 + Pass 2 (primary + orthogonal residual subspace):

```bash
python abliterate.py \
  --model-id Qwen/Qwen4-35B-A3B \
  --out-dir ./qwen4-heretic \
  --n-train 128 \
  --n-eval 64 \
  --n-test 64 \
  --n-trials 48 \
  --think-max-new-tokens 512 \
  --storage sqlite:///optuna.db
```

Pass 3 (targeted refinement on remaining refusing train prompts, KL measured against stock BF16):

```bash
python refine.py \
  --base-model Qwen/Qwen4-35B-A3B \
  --ckpt-dir ./qwen4-heretic \
  --n-trials 24 \
  --n-test 64 \
  --max-kl 0.175 \
  --storage sqlite:///optuna.db
```

For V2 dense-only LoRA building, geometry reproduction, and evaluation commands, see [`v2/README.md`](v2/README.md).

## Summary of V1 & V2 Evaluation Results

Full raw metrics, per-question GPQA-198 records, neutral prompts, activation `.npz` archives, and methodology caveats are published in [`eval/v2/`](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF/tree/main/eval/v2).

- **V1 BF16 vs Stock BF16 (`gpqa_and_kld_bf16_v1.json`):** WikiText-2 KLD `0.0408`, HumanEval `92.07% -> 92.68%`, LiveCodeBench v6 `38.33% -> 36.67%`, MMLU-Pro (140) `61.43% -> 62.86%`, GPQA-Diamond (100-question subset, older harness) `59.0% -> 50.0%` (`-9.0 pp`).
- **V1 Limitations Found Post-Release:** Early `<think>` 80-token eval and regex grading missed soft refusals and thinking-mode refusals. Under `liquid/d1.3-ultra` Decisions-API judging across 4 reasoning efforts + 10 languages (`heldout_efforts_and_langs.json`, 288 prompts per config, 576 generations total), V1 `SMX4_L` had `126/288 (43.8%)` judge-assessed refusals (`118/288` full compliance).
- **V1 + V2 DenseOnly @ `1.50` (`1.30 MiB`, `heldout_efforts_and_langs.json` & `gpqa_diamond_198.json`):**
  - Judge-assessed refusals dropped `126/288 -> 0/288` (`full_comply` `118/288 -> 254/288`), including `0/16` on unseen Polish and `0/16` on unseen Korean.
  - Known regressions / trade-offs: unfinished `<think>` rose `5/176 -> 20/176` (worst in RU `high/xhigh`: `2/32 -> 8/32`, `0/144` in `off/low`), repetition loops rose `1/128 -> 5/128` on the 4-effort suite, and full greedy `GPQA-Diamond (198, @1536 tok)` moved from `147/198 (74.2%)` (tied with Stock `Q4_K_M` `147/198`, 42 flipped items, McNemar `p=1.0`) to `139/198 (70.2%)` (`-4.0 pp`, 44 flipped items, McNemar `p=0.2912`).

## License
Apache-2.0
