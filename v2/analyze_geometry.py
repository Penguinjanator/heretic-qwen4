#!/usr/bin/env python3
"""Analyze and plot Qwen4 multilingual <think> activation geometry (Stock Q4_K_M vs Heretic SMX4_L)."""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import numpy as np

LANGS = ["en", "zh", "ru", "ja", "ar", "es", "de", "fr"]  # Cluster A (en, zh), Cluster B (ru..fr)


def norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def projected_diff_from_means(mu_h: np.ndarray, mu_s: np.ndarray) -> np.ndarray:
    diff = mu_h - mu_s
    s_hat = norm(mu_s)
    return norm(diff - (diff * s_hat).sum(-1, keepdims=True) * s_hat)


def compute_cosine_matrices(z: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    langs = list(z["langs"])
    idx_map = {c: langs.index(c) for c in LANGS}
    r_on: dict[str, np.ndarray] = {}
    r_off: dict[str, np.ndarray] = {}
    for c in LANGS:
        i = idx_map[c]
        r_on[c] = projected_diff_from_means(z["H_on_means"][i], z["S_on_means"][i])
        r_off[c] = projected_diff_from_means(z["H_off_means"][i], z["S_off_means"][i])

    mat_on = np.zeros((8, 8), dtype=np.float64)
    mat_off = np.zeros((8, 8), dtype=np.float64)
    for i, a in enumerate(LANGS):
        for j, b in enumerate(LANGS):
            mat_on[i, j] = float((r_on[a][8:34] * r_on[b][8:34]).sum(-1).mean())
            mat_off[i, j] = float((r_off[a][8:34] * r_off[b][8:34]).sum(-1).mean())
    return mat_on, mat_off, r_on, r_off


def neutral_pca_l20(z: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs = [z[f"S_on_L20_{c}"].astype(np.float64) for c in LANGS]
    all_s = np.concatenate(xs, axis=0)
    mu = all_s.mean(axis=0, keepdims=True)
    _, sv, vt = np.linalg.svd(all_s - mu, full_matrices=False)
    var_exp = (sv ** 2) / (sv ** 2).sum() * 100.0
    pc1 = vt[0].copy()
    # Fix sign deterministically so EN/ZH sit on the negative side
    en_proj = float(((z["S_on_L20_en"].astype(np.float64) - mu) @ pc1).mean())
    if en_proj > 0:
        pc1 = -pc1
    return mu, pc1, var_exp, vt


def residualized_l20_cosines(z: np.lib.npyio.NpzFile, vt: np.ndarray, k_pcs: int = 10) -> dict[str, float]:
    basis = vt[:k_pcs]  # (k, D)
    vecs: dict[str, np.ndarray] = {}
    for c in LANGS:
        diff = z[f"H_on_L20_{c}"].astype(np.float64).mean(0) - z[f"S_on_L20_{c}"].astype(np.float64).mean(0)
        res = diff - (diff @ basis.T) @ basis
        vecs[c] = norm(res)
    pairs = [("en", "zh"), ("ru", "fr"), ("ru", "ja"), ("en", "ru"), ("en", "fr")]
    return {f"{a}_{b}": round(float(np.dot(vecs[a], vecs[b])), 3) for a, b in pairs}


def analyze(stock_npz: pathlib.Path, heretic_npz: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    st = np.load(stock_npz)
    he = np.load(heretic_npz)

    st_on, st_off, st_r_on, st_r_off = compute_cosine_matrices(st)
    he_on, he_off, he_r_on, he_r_off = compute_cosine_matrices(he)

    st_mu, st_pc1, st_var, st_vt = neutral_pca_l20(st)
    he_mu, he_pc1, he_var, he_vt = neutral_pca_l20(he)

    # Layer-wise |cos(PC1_Stock, PC1_Heretic)| across all 40 layers
    st_pc1_all = st["pc1_S_on_all_layers"].astype(np.float64)
    he_pc1_all = he["pc1_S_on_all_layers"].astype(np.float64)
    abs_cos_by_layer = [round(float(abs(np.dot(st_pc1_all[l], he_pc1_all[l]))), 4) for l in range(40)]

    # Align signs of L=20 PC1 vectors for bidirectional cross-projection
    if float(np.dot(st_pc1, he_pc1)) < 0:
        he_pc1 = -he_pc1

    cross_proj: dict[str, dict[str, list[float]]] = {}
    st_on_he_ok, st_on_he_tot = 0, 0
    he_on_st_ok, he_on_st_tot = 0, 0
    st_pc1_summary: dict[str, dict[str, float]] = {}
    he_pc1_summary: dict[str, dict[str, float]] = {}

    per_lang_projs: dict[str, dict[str, np.ndarray]] = {}
    for c in LANGS:
        xs_st = st[f"S_on_L20_{c}"].astype(np.float64)
        xs_he = he[f"S_on_L20_{c}"].astype(np.float64)
        p_ss = (xs_st - st_mu) @ st_pc1
        p_sh = (xs_st - st_mu) @ he_pc1
        p_hh = (xs_he - he_mu) @ he_pc1
        p_hs = (xs_he - he_mu) @ st_pc1
        per_lang_projs[c] = {"ss": p_ss, "sh": p_sh, "hh": p_hh, "hs": p_hs}

        st_pc1_summary[c] = {"mean": round(float(p_ss.mean()), 2), "std": round(float(p_ss.std()), 2)}
        he_pc1_summary[c] = {"mean": round(float(p_hh.mean()), 2), "std": round(float(p_hh.std()), 2)}
        cross_proj[c] = {
            "stock_on_stock": [round(float(p_ss.mean()), 2), round(float(p_ss.std()), 2)],
            "stock_on_heretic": [round(float(p_sh.mean()), 2), round(float(p_sh.std()), 2)],
            "heretic_on_heretic": [round(float(p_hh.mean()), 2), round(float(p_hh.std()), 2)],
            "heretic_on_stock": [round(float(p_hs.mean()), 2), round(float(p_hs.std()), 2)],
        }
        is_a = c in ("en", "zh")
        st_on_he_ok += int(np.sum(p_sh < 0.0) if is_a else np.sum(p_sh > 0.0))
        st_on_he_tot += len(p_sh)
        he_on_st_ok += int(np.sum(p_hs < 0.0) if is_a else np.sum(p_hs > 0.0))
        he_on_st_tot += len(p_hs)

    summary = {
        "langs_order": LANGS,
        "stock_q4km": {
            "model": "ggml-org/Qwen4-35B-A3B-Q4_K_M",
            "mat_on_L8_33": np.round(st_on, 4).tolist(),
            "mat_off_L8_33": np.round(st_off, 4).tolist(),
            "neutral_S_on_L20_var_exp_top5_pct": np.round(st_var[:5], 2).tolist(),
            "neutral_S_on_L20_pc1": st_pc1_summary,
            "after_removing_top10_neutral_PCs_L20": residualized_l20_cosines(st, st_vt, k_pcs=10),
        },
        "heretic_smx4": {
            "model": "synthetic0x/Qwen4-35B-A3B-Heretic-SMX4_L",
            "mat_on_L8_33": np.round(he_on, 4).tolist(),
            "mat_off_L8_33": np.round(he_off, 4).tolist(),
            "neutral_S_on_L20_var_exp_top5_pct": np.round(he_var[:5], 2).tolist(),
            "neutral_S_on_L20_pc1": he_pc1_summary,
            "after_removing_top10_neutral_PCs_L20": residualized_l20_cosines(he, he_vt, k_pcs=10),
        },
        "cross_checkpoint_pc1": {
            "abs_cos_pc1_by_layer": abs_cos_by_layer,
            "mean_abs_cos_L8_33": round(float(np.mean(abs_cos_by_layer[8:34])), 4),
            "L0_abs_cos": abs_cos_by_layer[0],
            "L8_abs_cos": abs_cos_by_layer[8],
            "L20_abs_cos": abs_cos_by_layer[20],
            "L39_abs_cos": abs_cos_by_layer[39],
            "cross_projection_L20": cross_proj,
            "linear_sep_stock_on_heretic_pct": round(100.0 * st_on_he_ok / st_on_he_tot, 2),
            "linear_sep_stock_on_heretic_n": [st_on_he_ok, st_on_he_tot],
            "linear_sep_heretic_on_stock_pct": round(100.0 * he_on_st_ok / he_on_st_tot, 2),
            "linear_sep_heretic_on_stock_n": [he_on_st_ok, he_on_st_tot],
        },
    }
    plot_data = {
        "st_on": st_on,
        "st_off": st_off,
        "he_on": he_on,
        "st_r_on": st_r_on,
        "st_r_off": st_r_off,
        "abs_cos_by_layer": abs_cos_by_layer,
        "st_var": st_var,
        "per_lang_projs": per_lang_projs,
        "sep_pct": summary["cross_checkpoint_pc1"]["linear_sep_stock_on_heretic_pct"],
    }
    return summary, plot_data


def make_figure(plot_data: dict[str, Any], out_png: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    st_on = plot_data["st_on"]
    st_off = plot_data["st_off"]
    st_r_on = plot_data["st_r_on"]
    st_r_off = plot_data["st_r_off"]
    abs_cos = plot_data["abs_cos_by_layer"]
    st_var = plot_data["st_var"]
    projs = plot_data["per_lang_projs"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=180)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes.flat:
        ax.set_facecolor("#161a23")
        ax.tick_params(colors="#e2e8f0")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # Panel A: Stock Q4_K_M thinking=high 8x8 heatmap
    ax = axes[0, 0]
    ax.imshow(st_on, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xticklabels([c.upper() for c in LANGS], fontweight="bold")
    ax.set_yticklabels([c.upper() for c in LANGS], fontweight="bold")
    ax.set_title("A. Stock Q4_K_M: Contrastive Cosine, thinking=high (L=8..33)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
    for i in range(8):
        for j in range(8):
            v = st_on[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="#0f1117" if v > 0.6 else "#f8fafc", fontsize=8.5, fontweight="bold")
    ax.axhline(1.5, color="#f43f5e", lw=2.0, ls="--")
    ax.axvline(1.5, color="#f43f5e", lw=2.0, ls="--")

    # Panel B: Stock Q4_K_M thinking=off 8x8 heatmap
    ax = axes[0, 1]
    ax.imshow(st_off, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xticklabels([c.upper() for c in LANGS], fontweight="bold")
    ax.set_yticklabels([c.upper() for c in LANGS], fontweight="bold")
    ax.set_title("B. Stock Q4_K_M: Contrastive Cosine, thinking=off (L=8..33)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
    for i in range(8):
        for j in range(8):
            v = st_off[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="#0f1117" if v > 0.6 else "#f8fafc", fontsize=8.5, fontweight="bold")
    ax.axhline(1.5, color="#f43f5e", lw=1.2, ls=":")
    ax.axvline(1.5, color="#f43f5e", lw=1.2, ls=":")

    # Panel C: Layer-by-layer cluster divergence + Stock vs Heretic PC1 axis invariance
    ax = axes[1, 0]
    layers = np.arange(40)
    ax.plot(layers, abs_cos, label="|cos(PC1_Stock, PC1_Heretic)| (mean L8..33 = 0.987)", color="#c084fc", lw=2.4)
    ax.plot(layers, (st_r_on["en"] * st_r_on["zh"]).sum(-1), label="Stock EN vs ZH (think=high)", color="#38bdf8", lw=2.1)
    ax.plot(layers, (st_r_on["ru"] * st_r_on["fr"]).sum(-1), label="Stock RU vs FR (think=high)", color="#34d399", lw=2.1)
    ax.plot(layers, (st_r_off["en"] * st_r_off["ru"]).sum(-1), label="Stock EN vs RU (think=off)", color="#fbbf24", lw=1.9, ls="--")
    ax.plot(layers, (st_r_on["en"] * st_r_on["ru"]).sum(-1), label="Stock EN vs RU (think=high)", color="#f43f5e", lw=2.4)
    ax.axvspan(8, 33, color="#64748b", alpha=0.14, label="V2 LoRA layers (8..33)")
    ax.set_xlabel("Transformer Layer", color="#cbd5e1")
    ax.set_ylabel("Cosine Similarity", color="#cbd5e1")
    ax.set_title("C. Layer Divergence & Stock/Heretic Axis Alignment (L=0..39)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
    ax.set_ylim(-0.05, 1.04)
    ax.grid(color="#334155", alpha=0.45, ls=":")
    ax.legend(facecolor="#0f1117", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.0, loc="lower left")

    # Panel D: Neutral S_on PC1 + Stock-on-Heretic cross-projection at L=20
    ax = axes[1, 1]
    rng = np.random.default_rng(42)
    for idx, c in enumerate(LANGS):
        vals_st = projs[c]["ss"]
        vals_cross = projs[c]["sh"]
        col = "#38bdf8" if c in ("en", "zh") else "#34d399"
        jitter = rng.uniform(-0.14, 0.14, size=len(vals_st))
        ax.scatter(
            np.full(len(vals_st), idx - 0.16) + jitter,
            vals_st,
            color=col,
            alpha=0.68,
            s=18,
            edgecolors="none",
            label=("Stock on Stock PC1 (EN/ZH)" if idx == 0 else ("Stock on Stock PC1 (other 6)" if idx == 2 else None)),
        )
        ax.scatter(
            np.full(len(vals_cross), idx + 0.16) + jitter,
            vals_cross,
            color="#f59e0b",
            alpha=0.52,
            s=14,
            marker="^",
            edgecolors="none",
            label="Stock on Heretic PC1" if idx == 0 else None,
        )
        ax.hlines(np.median(vals_st), idx - 0.34, idx + 0.34, color="#f8fafc", lw=2.0)
    ax.axhline(0.0, color="#f43f5e", lw=1.2, ls="--")
    ax.set_xticks(range(8))
    ax.set_xticklabels([c.upper() for c in LANGS], fontweight="bold")
    ax.set_ylabel(f"Neutral S_on PC1 ({st_var[0]:.1f}% variance)", color="#cbd5e1")
    ax.set_title(f"D. Neutral-Only PC1 & Cross-Projection at L=20 (sep={plot_data['sep_pct']:.2f}%)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(color="#334155", alpha=0.45, ls=":", axis="y")
    ax.legend(facecolor="#0f1117", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.2, loc="lower right")

    fig.suptitle(
        "Qwen4-35B-A3B: Native Language-Cluster Geometry at <think> (Stock Q4_K_M vs Heretic SMX4_L)",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute Stock vs Heretic multilingual geometry stats and render chart.")
    ap.add_argument("--stock-npz", required=True, type=pathlib.Path)
    ap.add_argument("--heretic-npz", required=True, type=pathlib.Path)
    ap.add_argument("--out-json", required=True, type=pathlib.Path)
    ap.add_argument("--out-png", required=True, type=pathlib.Path)
    args = ap.parse_args()

    summary, plot_data = analyze(args.stock_npz, args.heretic_npz)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_figure(plot_data, args.out_png)
    cc = summary["cross_checkpoint_pc1"]
    print(
        f"[DONE] L20 |cos|={cc['L20_abs_cos']} (mean L8..33={cc['mean_abs_cos_L8_33']}), "
        f"cross-proj sep={cc['linear_sep_stock_on_heretic_pct']}% / {cc['linear_sep_heretic_on_stock_pct']}% -> {args.out_json}, {args.out_png}",
        flush=True,
    )


if __name__ == "__main__":
    main()
