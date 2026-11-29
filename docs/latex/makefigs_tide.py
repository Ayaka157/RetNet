"""Generate vector PDF figures for the SWA-RetNet-v2 & Tide (SFT v3) technical reports.

Reads actual logged metrics from D:\\RetNet-backups\\retnet_v2\\ and logs\\retnet_v2\\
and writes four publication-grade vector PDFs under docs/latex/figures/tide_v3/.

Run:
    C:\\Tools\\Miniconda3\\envs\\AI\\python.exe docs/latex/makefigs_tide.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BACKUP = Path(os.environ.get("RETNET_V2_LOG_DIR", str(ROOT / "logs" / "retnet_v2_archive")))
LOGS = ROOT / "logs" / "retnet_v2"
OUT_DIR = Path(__file__).resolve().parent / "figures" / "tide_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling (plain, print-safe, colorblind-friendly palette)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "lines.linewidth": 1.45,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#1f5a99"
C_ORANGE = "#c95b1e"
C_TEAL = "#1b7f79"
C_PURPLE = "#6c4b9e"
C_RED = "#b83333"
C_DARK = "#22262c"
C_GRAY = "#6e7681"


def load_jsonl(path: Path) -> List[Dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def fig1_pretrain() -> None:
    """Fig 1: Pretraining 4-domain val CE (2k WSD Stable + 4k Decay) & Delta-Retention gate stability."""
    r2k = [r for r in load_jsonl(BACKUP / "logs" / "pretrain_2k_metrics.jsonl") if r.get("type") == "eval"]
    r4k = [r for r in load_jsonl(BACKUP / "logs" / "pretrain_4k_metrics.jsonl") if r.get("type") == "eval"]
    rows = r2k + r4k

    toks = np.array([r["tokens_seen"] / 1e9 for r in rows])
    en = np.array([r["val"]["en_edu"] for r in rows])
    zh_edu = np.array([r["val"]["zh_edu"] for r in rows])
    zh_hq = np.array([r["val"]["zh_hq"] for r in rows])
    math_v = np.array([r["val"]["math"] for r in rows])
    mean_v = np.array([r["val"]["mean"] for r in rows])

    a_min = np.array([r["gates"]["alpha_min"] for r in rows])
    a_max = np.array([r["gates"]["alpha_max"] for r in rows])
    b_mean = np.array([r["gates"]["beta_mean"] for r in rows])
    # Convert alpha_max to half-life in tokens: ln(2) / (-ln(alpha_max))
    hl_max = np.log(2.0) / (-np.log(np.clip(a_max, 1e-6, 1.0 - 1e-9)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.75), dpi=300)

    # Panel A: 4-domain held-out val CE
    ax1.plot(toks, en, color=C_BLUE, label="en_edu (42%)")
    ax1.plot(toks, zh_edu, color=C_TEAL, label="zh_edu (24%)")
    ax1.plot(toks, zh_hq, color=C_PURPLE, label="zh_hq (20%)")
    ax1.plot(toks, math_v, color=C_ORANGE, label="math (14%)")
    ax1.plot(toks, mean_v, color=C_DARK, linewidth=1.8, linestyle="-", label="4-domain mean")

    wsd_tok = 4.718592
    ax1.axvline(wsd_tok, color=C_RED, linestyle=":", linewidth=1.1)
    ax1.axvspan(wsd_tok, toks[-1] + 0.08, color="#fde8e8", alpha=0.45, zorder=0)
    ax1.text(wsd_tok - 0.14, 5.18, "2k WSD Stable\n(6e-4)", ha="right", va="top", fontsize=6.9, color=C_GRAY)
    ax1.text(wsd_tok + 0.06, 5.18, "4k\nDecay", ha="left", va="top", fontsize=6.9, color=C_RED)
    ax1.annotate("2.7649", xy=(wsd_tok, 2.7649), xytext=(3.15, 2.40),
                 fontsize=7.2, color=C_DARK,
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.7))
    ax1.annotate("2.6035\n(-0.161)", xy=(toks[-1], 2.6035), xytext=(4.32, 2.13),
                 fontsize=7.1, fontweight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.75))

    ax1.set_title("(a) Held-out Validation CE Across Pretraining")
    ax1.set_xlabel("Cumulative Pretraining Tokens (B)")
    ax1.set_ylabel("Cross-Entropy Loss (nat)")
    ax1.set_xlim(0.0, 5.65)
    ax1.set_ylim(1.80, 5.35)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.35, 0.98), frameon=True, framealpha=0.92, edgecolor="#d0d7de", ncol=1)

    # Panel B: Gate stability (max half-life & beta_mean)
    ax2.plot(toks, hl_max / 1000.0, color=C_BLUE, label=r"Max head half-life ($10^3$ tok)")
    ax2.axvline(wsd_tok, color=C_RED, linestyle=":", linewidth=1.1)
    ax2.axhline(1.649, color=C_GRAY, linestyle="--", linewidth=0.9, label="Legacy v21.2 collapse (1.65k)")
    ax2.set_title("(b) Delta-Retention Gate Stability (FP32)")
    ax2.set_xlabel("Cumulative Pretraining Tokens (B)")
    ax2.set_ylabel(r"Slowest Head Half-Life ($10^3$ tok)", color=C_BLUE)
    ax2.tick_params(axis="y", labelcolor=C_BLUE)
    ax2.set_xlim(0.0, 5.65)
    ax2.set_ylim(0.0, 15.5)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(toks, b_mean, color=C_ORANGE, linestyle="-.", label=r"Mean update gate $\bar{\beta}_t$")
    ax2b.plot(toks, a_min, color=C_TEAL, linestyle=":", label=r"Min decay $\alpha_{\min}$")
    ax2b.set_ylabel(r"Gate Value ($\bar{\beta}_t,\; \alpha_{\min}$)", color=C_ORANGE)
    ax2b.tick_params(axis="y", labelcolor=C_ORANGE)
    ax2b.set_ylim(0.35, 1.05)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center left",
               bbox_to_anchor=(0.02, 0.50), frameon=True, framealpha=0.92, edgecolor="#d0d7de")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "fig-tide-pretrain.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_sft_v3() -> None:
    """Fig 2: SFT v3 (Tide) 5,600-step multi-objective validation & supervised/masked token split."""
    rows = [r for r in load_jsonl(BACKUP / "milestone_sft_v3_tide" / "logs" / "sft_v3_metrics.jsonl")
            if r.get("event") == "val"]
    steps = np.array([r["step"] for r in rows])
    w_loss = np.array([r["weighted"] for r in rows])
    dlg = np.array([r["dialogue"] for r in rows])
    tide = np.array([r["tide"] for r in rows])
    mem = np.array([r["memory"] for r in rows])
    lm = np.array([r["lm"] for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.75), dpi=300)

    # Panel A: Main CE trajectories
    ax1.plot(steps, dlg, color=C_BLUE, marker="o", markersize=2.8, label="dialogue (w=0.44)")
    ax1.plot(steps, tide, color=C_PURPLE, marker="s", markersize=2.6, label="tide+CoT (w=0.28)")
    ax1.plot(steps, lm, color=C_ORANGE, marker="^", markersize=2.6, label="lm replay (w=0.14)")
    ax1.plot(steps, w_loss, color=C_DARK, linewidth=1.75, label="weighted total")
    ax1.axhline(1.9534, color=C_BLUE, linestyle="--", linewidth=0.9, alpha=0.75, label="SFT v2 dialogue (1.953)")

    ax1.annotate("1.7677\n(-0.186 vs v2)", xy=(5600, 1.7677), xytext=(3650, 2.02),
                 fontsize=7.0, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75))
    ax1.annotate("LM drift\n+0.032 nat", xy=(5600, 2.6420), xytext=(3950, 2.43),
                 fontsize=7.0, color=C_ORANGE,
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.7))

    ax1.set_title("(a) SFT v3 (Tide) Held-out Objective CE")
    ax1.set_xlabel("Optimization Step (64 seq/step, 4k ctx)")
    ax1.set_ylabel("Validation CE (nat)")
    ax1.set_xlim(-150, 5850)
    ax1.set_ylim(1.52, 2.82)
    ax1.legend(loc="center left", bbox_to_anchor=(0.14, 0.56), frameon=True, framealpha=0.94, edgecolor="#d0d7de", fontsize=6.7)

    # Panel B: Memory rapid convergence + supervised vs masked token bar inset/dual view
    # Better: clean horizontal bar of SFT v3 token budget + memory convergence inset?
    # Even cleaner: plot Memory CE on Panel B with log-like / clean scale AND show SFT v2 vs v3 token hygiene.
    # Let's make Panel B a clean grouped bar comparing SFT v2 vs SFT v3 token composition (supervised vs masked).
    cats = ["Dialogue", "Tide+CoT", "LM Replay", "Memory\n(sup.)", "Masked\nFillers"]
    v2_m = [25.11, 0.00, 14.41, 4.31, 0.00]
    v3_m = [52.09, 15.63, 28.58, 0.79, 30.80]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax2.bar(x - w / 2, v2_m, w, color="#9aa4b2", edgecolor=C_DARK, linewidth=0.5, label="SFT v2 (43.8M sup.)")
    b2 = ax2.bar(x + w / 2, v3_m, w, color=[C_BLUE, C_PURPLE, C_ORANGE, C_TEAL, C_RED],
                 edgecolor=C_DARK, linewidth=0.5, label="Tide SFT v3 (97.1M sup. + 30.8M mask)")

    for rect, val in zip(b1, v2_m):
        if val > 0.05:
            ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.9, f"{val:.1f}",
                     ha="center", va="bottom", fontsize=6.6, color=C_GRAY)
    for rect, val in zip(b2, v3_m):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.9, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_DARK)

    ax2.set_title("(b) Token Budget: SFT v2 vs. Tide SFT v3")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.3)
    ax2.set_ylabel("Tokens (Millions)")
    ax2.set_ylim(0, 65)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#d0d7de", fontsize=6.8)

    # Small clean annotation on memory CE convergence
    ax2.text(0.97, 0.74, "Memory val CE:\n3.5924 -> 0.0168\n(step 0 -> 5,600)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.8,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#f4f7fa", edgecolor="#c5ced8", lw=0.6))

    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT_DIR / "fig-tide-sft-v3.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_context() -> None:
    """Fig 3: 4k beyond-SWA context utilization (8-bucket curve & two-arm Delta_marginal with 95% CI)."""
    base4k = json.loads((LOGS / "eval_context_milestone_base_4k.json").read_text(encoding="utf-8"))
    sft2 = json.loads((LOGS / "eval_context_sft_stage2_4k.json").read_text(encoding="utf-8"))
    tide3 = json.loads((LOGS / "eval_context_sft_v3_tide_4k.json").read_text(encoding="utf-8"))
    st2k = json.loads((LOGS / "eval_context_step002000.json").read_text(encoding="utf-8"))
    st6k = json.loads((LOGS / "eval_context_step006000.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.75), dpi=300)

    # Panel A: 8-bucket within-document position curve (0..4096, 512 tokens per bucket)
    bx = np.arange(1, 9) * 512 - 256  # bucket centers
    ax1.plot(bx, base4k["two_arm_en"]["buckets_8"], color=C_GRAY, linestyle="--", marker="o", markersize=2.6, label="Base 4k (EN)")
    ax1.plot(bx, tide3["two_arm_en"]["buckets_8"], color=C_BLUE, marker="o", markersize=3.0, label="Tide SFT v3 (EN)")
    ax1.plot(bx, base4k["two_arm_zh"]["buckets_8"], color="#c9956b", linestyle="--", marker="s", markersize=2.5, label="Base 4k (ZH)")
    ax1.plot(bx, tide3["two_arm_zh"]["buckets_8"], color=C_ORANGE, marker="s", markersize=3.0, label="Tide SFT v3 (ZH)")
    ax1.axvline(512, color=C_RED, linestyle=":", linewidth=1.0)
    ax1.text(560, 3.09, "SWA W=512\nboundary", fontsize=6.9, color=C_RED, va="top")

    ax1.set_title("(a) 4k Within-Document Position CE (8 Buckets)")
    ax1.set_xlabel("Token Position Within 4,096-Token Window")
    ax1.set_ylabel("Bucket Mean CE (nat)")
    ax1.set_xticks([512, 1024, 2048, 3072, 4096])
    ax1.set_xlim(0, 4200)
    ax1.set_ylim(2.34, 3.16)
    ax1.legend(loc="lower center", frameon=True, framealpha=0.94, edgecolor="#d0d7de", ncol=2, fontsize=6.7)

    # Panel B: Two-arm marginal context gain across checkpoints with 95% bootstrap CI
    labels = ["Step 2k\n(0.5B)", "Step 6k\n(1.6B)", "Base 4k\n(5.5B)", "SFT v2\n(stage2)", "Tide\n(SFT v3)"]
    ckpts = [st2k, st6k, base4k, sft2, tide3]
    en_d = np.array([c["two_arm_en"]["delta_marginal"] for c in ckpts])
    en_lo = en_d - np.array([c["two_arm_en"]["delta_ci95"][0] for c in ckpts])
    en_hi = np.array([c["two_arm_en"]["delta_ci95"][1] for c in ckpts]) - en_d

    zh_d = np.array([c["two_arm_zh"]["delta_marginal"] for c in ckpts])
    zh_lo = zh_d - np.array([c["two_arm_zh"]["delta_ci95"][0] for c in ckpts])
    zh_hi = np.array([c["two_arm_zh"]["delta_ci95"][1] for c in ckpts]) - zh_d

    x = np.arange(len(labels))
    w = 0.34
    ax2.bar(x - w / 2, en_d, w, yerr=[en_lo, en_hi], capsize=2.6, error_kw={"lw": 0.9, "ecolor": C_DARK},
            color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label=r"EN $\Delta_{\mathrm{marginal}}$ (95% CI)")
    ax2.bar(x + w / 2, zh_d, w, yerr=[zh_lo, zh_hi], capsize=2.6, error_kw={"lw": 0.9, "ecolor": C_DARK},
            color=C_ORANGE, edgecolor=C_DARK, linewidth=0.5, label=r"ZH $\Delta_{\mathrm{marginal}}$ (95% CI)")
    ax2.axhline(0.0211, color=C_RED, linestyle="--", linewidth=1.0, label="Legacy v21.1 (+0.0211)")

    ax2.set_title(r"(b) Beyond-SWA Two-Arm Context Gain ($\mathrm{CE}_{512}-\mathrm{CE}_{4096}$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.2)
    ax2.set_ylabel(r"$\Delta_{\mathrm{marginal}}$ (nat, higher = better)")
    ax2.set_ylim(0.0, 0.118)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#d0d7de", fontsize=6.8)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT_DIR / "fig-tide-context.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_o1_scaling() -> None:
    """Fig 4: Local RTX 3070 O(1) decode throughput & peak VRAM across 512 / 2048 / 4096."""
    fc = json.loads((LOGS / "eval_full_comparison.json").read_text(encoding="utf-8"))
    tide14 = json.loads((LOGS / "eval_tide_v3_full14.json").read_text(encoding="utf-8"))

    lens_v2 = [512, 2048, 4096]
    lens_v21 = [512, 2048]

    tps_tide = [tide14["o1_scaling"][str(L)]["tok_per_s"] for L in lens_v2]
    tps_sft2 = [fc["models"]["swa_retnet_v2_stage2"]["o1_scaling"][str(L)]["tok_per_s"] for L in lens_v2]
    tps_v21 = [fc["models"]["v21_3_chat"]["o1_scaling"][str(L)]["tok_per_s"] for L in lens_v21]

    vram_tide = [tide14["o1_scaling"][str(L)]["peak_vram_mb"] / 1024.0 for L in lens_v2]
    vram_v21 = [fc["models"]["v21_3_chat"]["o1_scaling"][str(L)]["peak_vram_mb"] / 1024.0 for L in lens_v21]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.65), dpi=300)

    # Panel A: Throughput
    ax1.plot(lens_v2, tps_tide, color=C_BLUE, marker="o", markersize=4.5, label="Tide SFT v3 (513M, 4k)")
    ax1.plot(lens_v2, tps_sft2, color=C_TEAL, linestyle="--", marker="s", markersize=4.0, label="SFT v2 stage2 (513M, 4k)")
    ax1.plot(lens_v21, tps_v21, color=C_GRAY, linestyle=":", marker="^", markersize=4.5, label="Legacy v21.3-chat (504M, 2k max)")
    for L, y in zip(lens_v2, tps_tide):
        ax1.text(L, y + 0.85, f"{y:.1f}", ha="center", va="bottom", fontsize=7.2, color=C_BLUE, fontweight="bold")
    ax1.set_title("(a) Decode Throughput on Local RTX 3070 (BF16)")
    ax1.set_xlabel("Context Length (tokens)")
    ax1.set_ylabel("Decode Speed (tok/s)")
    ax1.set_xticks([512, 2048, 4096])
    ax1.set_xlim(250, 4400)
    ax1.set_ylim(7.0, 28.5)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#d0d7de", fontsize=6.9)

    # Panel B: Peak VRAM + constant O(1) cache callout
    ax2.plot(lens_v2, vram_tide, color=C_BLUE, marker="o", markersize=4.5, label="SWA-RetNet-v2 / Tide (prefill+decode)")
    ax2.plot(lens_v21, vram_v21, color=C_GRAY, linestyle=":", marker="^", markersize=4.5, label="Legacy v21.3-chat (2k max)")
    ax2.text(512, vram_tide[0] - 0.14, f"{vram_tide[0]:.2f} GB", ha="center", va="top", fontsize=7.1, color=C_BLUE, fontweight="bold")
    ax2.text(2048, vram_tide[1] + 0.10, f"{vram_tide[1]:.2f} GB", ha="center", va="bottom", fontsize=7.1, color=C_BLUE, fontweight="bold")
    ax2.text(4096, vram_tide[2] + 0.10, f"{vram_tide[2]:.2f} GB", ha="center", va="bottom", fontsize=7.1, color=C_BLUE, fontweight="bold")
    ax2.text(512, vram_v21[0] + 0.09, f"{vram_v21[0]:.2f} GB", ha="center", va="bottom", fontsize=6.9, color=C_GRAY)
    ax2.text(2048, vram_v21[1] + 0.08, f"{vram_v21[1]:.2f} GB", ha="center", va="bottom", fontsize=6.9, color=C_GRAY)

    ax2.text(0.97, 0.06, "Constant O(1) decode cache:\n14.79 MiB (Delta 11.88 + SWA 2.50\n+ Conv1d 0.42 MiB) at any length",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.7,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#f4f7fa", edgecolor="#c5ced8", lw=0.6))

    ax2.set_title("(b) Peak GPU Memory Footprint (RTX 3070, 8 GB)")
    ax2.set_xlabel("Context Length (tokens)")
    ax2.set_ylabel("Peak Allocated VRAM (GB)")
    ax2.set_xticks([512, 2048, 4096])
    ax2.set_xlim(250, 4400)
    ax2.set_ylim(0.45, 3.25)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#d0d7de", fontsize=6.9)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT_DIR / "fig-tide-o1-scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig1_pretrain()
    fig2_sft_v3()
    fig3_context()
    fig4_o1_scaling()
    for p in sorted(OUT_DIR.glob("*.pdf")):
        print(f"OK {p.name:28s} {p.stat().st_size:8,d} bytes")


if __name__ == "__main__":
    main()
