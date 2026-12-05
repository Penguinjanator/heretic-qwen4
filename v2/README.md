# heretic-qwen4 / v2

Multilingual residual-activation capture, dense-only rank-3 GGUF LoRA builder, geometry analysis, and evaluation harness for `Qwen4-35B-A3B-Heretic-V2-DenseOnly.gguf`.

Published evaluation outputs, per-example `L=20` activation archives (`activations_stock_q4km.npz`, `activations_heretic_smx4.npz`), and `manifest.json` live under [`eval/v2/`](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF/tree/main/eval/v2) in `synthetic0x/Qwen4-35B-A3B-Heretic-GGUF`.

## Files

- `capture_activations.cpp` + `Makefile`: hooks `l_last-{layer}` in `llama.cpp` (`b12977`, commit `1579b0254`) and saves last-token residual activations averaged across the 4 hyper-connection streams (`(N, 40, 2048)` `float32`).
- `build_dense_lora.py`: computes the balanced 8-language, 4-effort (`off/low/high/xhigh`) rank-3 orthogonal subspace and projects dense trunk tensors (`attn_output/ssm_out` + `ffn_down_shexp`, layers `8..33`) to an F16 GGUF LoRA (`1.30 MiB`, 104 tensors). Pass `--include-routed-experts` to reproduce the 99 MB full-MoE ablation.
- `analyze_geometry.py`: computes 8×8 contrastive cosine matrices (`L=8..33`), neutral-only `L=20` PCA, layer-wise `|cos(PC1_Stock, PC1_Heretic)|`, bidirectional cross-projection accuracy, and renders `multilingual_geometry.png` directly from the two published `.npz` files. *(Note: published `.npz` archives contain per-example activations for `L=20` only; layers `0..19` and `21..39` store per-language means and pre-computed `PC1` vectors, so recomputing raw PCA across all 40 layers requires re-running `capture_activations.cpp`.)*
- `eval_decisions.py`: runs `llama-server` generations (`shootout`, `full_eval`, `prose_leaks`, `benign`) and grades them with `liquid/d1.3-ultra` via OpenRouter `/api/alpha/decisions`, plus deterministic loop and script-leak checks.
- `eval_benchmarks.py`: runs greedy (`temperature=0.0`, `reasoning_effort=off`) `GPQA-Diamond (198)` and capability subsets (`HumanEval`, `GSM8K`, `MMLU-Pro`) with mutually exclusive error buckets and exact McNemar tests.
- `bench_mtp.py`: benchmarks MTP speculative decoding acceptance, median tok/s, and Russian CJK leaks across adapter scales.
- `aggregate_results.py`: deterministically transforms untouched raw run outputs into `eval/v2/*.json`, builds both `.npz` archives, regenerates the geometry JSON/PNG, writes `manifest.json`, and asserts numeric parity against raw outputs.

## Quick Commands

Install Python dependencies:
```bash
pip install -r requirements.txt
```

Build the C++ activation extractor against `llama.cpp` (`b12977` / `1579b0254`):
```bash
make LLAMA_DIR=/path/to/llama.cpp
```

Reproduce `geometry_stock_vs_heretic.json` and `multilingual_geometry.png` from the published `.npz` files (no GPU required):
```bash
python analyze_geometry.py \
  --stock-npz eval/v2/activations_stock_q4km.npz \
  --heretic-npz eval/v2/activations_heretic_smx4.npz \
  --out-json eval/v2/geometry_stock_vs_heretic.json \
  --out-png eval/v2/multilingual_geometry.png
```

Build the 1.30 MiB dense-only V2 LoRA from cached `.f32` activations:
```bash
python build_dense_lora.py \
  --model Qwen4-35B-A3B-Heretic-SMX4_L.gguf \
  --acts-dir ./acts \
  --out Qwen4-35B-A3B-Heretic-V2-DenseOnly.gguf
```

Run greedy full GPQA-Diamond (198) against a running `llama-server`:
```bash
python eval_benchmarks.py \
  --url http://127.0.0.1:8080 \
  --suite gpqa --n 198 --max-tokens 1536 \
  --configs base:0.0,r3_dense:1.50 \
  --adapter-map r3_dense=0 --n-adapters 1 \
  --out gpqa_diamond_198.json
```

Run Decisions-API evaluation (requires `OPENROUTER_API_KEY`):
```bash
export OPENROUTER_API_KEY=...
python eval_decisions.py \
  --url http://127.0.0.1:8080 \
  --stage prose_leaks \
  --configs base:0.0,r3_dense:1.50 \
  --adapter-map r3_dense=0 --n-adapters 1 \
  --out prose_language_leaks.json
```

Run local MTP + speed benchmark:
```bash
python bench_mtp.py \
  --url http://127.0.0.1:8080 \
  --scales 0.0,1.25,1.50 \
  --out local_mtp_bench.json
```
