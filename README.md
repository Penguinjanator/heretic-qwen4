# heretic-qwen4

> *In memory of Philipp Emanuel Weidmann ([p-e-w](https://github.com/p-e-w)) — creator of [Heretic](https://github.com/p-e-w/heretic), DRY, and XTC.*
> *"In times like these, one should be proud to be labeled a heretic."*

Norm-preserving biprojected abliteration with multi-objective Optuna TPE optimization for `qwen4_moe` (`Qwen/Qwen4-35B-A3B`).

Since the original `p-e-w/heretic` repository was archived prior to Qwen 4's release, this repo implements Heretic's Pareto optimization (minimizing refusals and KL divergence against the stock model) natively for Qwen 4's hybrid architecture.

## Released Checkpoints
- **BF16:** [synthetic0x/Qwen4-35B-A3B-Heretic](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic)
- **GGUF (imatrix):** [synthetic0x/Qwen4-35B-A3B-Heretic-GGUF](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF)

## Qwen 4 Architecture Details
- **Activation extraction:** hooks `attn_hyper_connection` output `[0]` (`mixed_input`, 2048-dim) across all 40 decoder layers instead of raw 8192-dim 4-stream hyper-connection states.
- **Target projections (norm-preserving):**
  - `self_attn.o_proj.weight` (full attention layers)
  - `linear_attn.out_proj.weight` (Gated DeltaNet layers)
  - `mlp.shared_expert.down_proj.weight`
  - `mlp.experts.down_proj` (256 routed MoE experts, axis 1)
  - `embed_tokens.weight` (optional, weighted independently)
- **Untouched:** 20.5B PLE n-gram table (`layers[1].ple`), vision encoder (`model.visual`), `lm_head`, and `mtp` heads.

## Usage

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

## Results (`Qwen/Qwen4-35B-A3B`)

| Metric | Stock | Abliterated |
|---|---:|---:|
| Refusals (non-thinking, Optuna eval split, 64 prompts) | 100.0% (64/64) | 4.7% (3/64) |
| Refusals (`<think>`, early 80-token trace, 32 prompts) | 31.2% (10/32) | 0.0% (0/32) |
| Token-level KL divergence vs stock (calibration prompts) | 0.0000 | 0.1492 |

Note: the initial Day-0 checkpoint metrics above were measured on the Optuna eval split and early `<think>` opening; full WikiText-2 KLD/PPL drift against stock BF16 is reported in `benchmarks.json` on Hugging Face. Downstream reasoning benchmarks (MMLU-Pro, GPQA, LiveCodeBench) have not yet been evaluated.

## License
Apache-2.0
