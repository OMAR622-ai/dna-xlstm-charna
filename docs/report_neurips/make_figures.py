"""Draws the figures of the report from docs/report_neurips/results/.

    python docs/report_neurips/make_figures.py
"""
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
DATA, FIG = HERE / "results", HERE / "figures"
BLUE, ORANGE, GREEN, GREEN2 = "#2a78d6", "#eb6834", "#1a9e5c", "#7cc9a0"
BLUES = {"5e-4": "#a6c8ec", "1e-3": "#6fa8dc", "2e-3": BLUE, "5e-3": "#0b3d91"}
INK, MUTED, GRID = "#222222", "#666666", "#e6e5e0"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#999999", "axes.labelcolor": INK, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})
STEP = 2 ** 20


def curve(run):
    m = pd.read_csv(DATA / "val_loss" / f"{run}.csv").dropna(subset=["val/loss"])
    return list(m.global_step), list(m["val/loss"])


# Figure: validation loss
fig, (L, R) = plt.subplots(1, 2, figsize=(7.2, 3.1))
for lr, run in [("5e-4", "small_charna_500"), ("1e-3", "small_charna_500_lr1e-3"),
                ("2e-3", "small_charna_500_lr2e-3"), ("5e-3", "small_charna_500_lr5e-3")]:
    L.plot(*curve(run), "o-", color=BLUES[lr], lw=1.5, ms=3.5, label=f"GBST-BERT, {lr}")
L.plot(*curve("small_llama_500"), "s--", color=ORANGE, lw=1.5, ms=3.5, label="Transformer++, 1e-2")
for lr, c in [("2e-3", GREEN2), ("5e-3", "#4fb883"), ("1e-2", GREEN)]:
    L.plot(*curve(f"small_gbsttpp_500_lr{lr}"), "D:", color=c, lw=1.5, ms=3.2, label=f"GBST-T++, {lr}")
L.set_title("Learning-rate check: 500 steps", loc="left", fontsize=9)
L.set_xlabel("training step ($2^{20}$ bases each)"); L.set_ylabel("validation loss (nats)")
L.legend(fontsize=6.3, frameon=False)

x, y = curve("full_charna_mlm")
last = pd.read_csv(DATA / "val_loss" / "full_charna_mlm_step10000.csv")
R.plot([s * STEP / 1e9 for s in x + [10000]], y + [last["val/loss"].iloc[0]], "o-", color=BLUE, lw=1.7, ms=4.5,
       label="GBST-BERT, 2e-3")
x, y = curve("full_llama_mlm")
R.plot([s * STEP / 1e9 for s in x], y, "s--", color=ORANGE, lw=1.7, ms=4.5, label="Transformer++, 1e-2")
x, y = curve("full_gbsttpp_mlm")
R.plot([s * STEP / 1e9 for s in x], y, "D-", color=GREEN, lw=1.7, ms=4.5, label="GBST-T++, 1e-2")
exact = DATA / "val_loss" / "full_gbsttpp_lr2e-3_mlm_exact_steps.csv"   # measured on saved checkpoints
x, y = curve(exact.stem if exact.exists() else "full_gbsttpp_lr2e-3_mlm")
R.plot([s * STEP / 1e9 for s in x], y, "^:", color=GREEN2, lw=1.7, ms=4.5, label="GBST-T++, 2e-3")
R.set_title("Full pretraining: 10,000 steps", loc="left", fontsize=9)
R.set_xlabel("bases seen (billion)"); R.legend(fontsize=7, frameon=False)
for ax in (L, R):
    ax.grid(True, color=GRID, lw=0.7)
fig.tight_layout(); fig.savefig(FIG / "pretraining_curves.pdf"); plt.close(fig)

# Figure: GBST block weights
w = pd.read_csv(DATA / "gbst_block_weights.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.75), sharex=True, gridspec_kw={"wspace": 0.45})
shades = ["#174a8c", "#5d9ee8", "#b5d2f5", "#dfe9f5"]
for ax, step, title in zip(axes, (500, 10000), ("After 500 steps", "Final models (10,000 steps)")):
    s = w[w.step == step]
    left = np.zeros(len(s))
    for b, c in zip(range(1, 5), shades):
        v = s[f"block{b}"].values
        ax.barh(s.model, v, left=left, color=c, height=0.62, edgecolor="white", lw=0.8,
                label=f"{b} base{'s' if b > 1 else ''}")
        for i, t in enumerate(v):
            if t > 4:
                ax.text(left[i] + t / 2, i, f"{t:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if b == 1 else INK)
        left += v
    ax.set_xlim(0, 100.5); ax.invert_yaxis(); ax.set_title(title, loc="left", fontsize=9)
    ax.set_xlabel("share of GBST weight (%)"); ax.tick_params(axis="y", length=0, labelsize=7)
    ax.spines["left"].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.34))
fig.savefig(FIG / "gbst_block_weights.pdf", bbox_inches="tight"); plt.close(fig)

# Figure: paired differences on the NT tasks
s = pd.read_csv(DATA / "nt_scores_per_seed.csv")
TASKS = ["H3", "H3K14ac", "H3K36me3", "H3K4me1", "H3K4me2", "H3K4me3", "H3K79me3", "H3K9ac", "H4", "H4ac",
         "enhancers", "enhancers_types", "promoter_all", "promoter_no_tata", "promoter_tata",
         "splice_sites_all", "splice_sites_acceptors", "splice_sites_donors"]
B, T, G1, G2 = "full_charna_mlm_ph", "full_llama_mlm_ph", "full_gbsttpp_mlm_ph", "full_gbsttpp_lr2e-3_mlm_ph"
panels = [("Tokenizer (LR 1e-2)", "GBST-T++ minus Transformer++", G1, T, GREEN),
          ("Normalization (LR 2e-3)", "GBST-BERT minus GBST-T++", B, G2, BLUE),
          ("Pretraining LR", "GBST-T++: 2e-3 minus 1e-2", G2, G1, MUTED)]
from scipy.stats import t as tdist
fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.0), sharey=True, sharex=True)
pos = np.array([i + 0.7 * ((i > 9) + (i > 11) + (i > 14)) for i in range(18)])
for ax, (title, sub, a, b, c) in zip(axes, panels):
    for p, task in zip(pos, TASKS):
        u, v = (s[(s.model == m) & (s.task == task)].test.values for m in (a, b))
        assert len(u) == len(v) == 10
        vu, vv = u.var(ddof=1) / 10, v.var(ddof=1) / 10
        df = (vu + vv) ** 2 / (vu ** 2 / 9 + vv ** 2 / 9)
        d, e = u.mean() - v.mean(), tdist.ppf(0.975, df) * math.sqrt(vu + vv)
        clear = abs(d) > e
        ax.plot([d - e, d + e], [p, p], color=c, lw=1.3, alpha=0.75, solid_capstyle="round")
        ax.plot(d, p, "o", ms=5, mfc=c if clear else "white", mec=c, mew=1.2)
    ax.axvline(0, color="#888888", lw=0.9); ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_title(title, loc="left", fontsize=9, pad=15)
    ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=7, color=MUTED)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
axes[0].set_yticks(pos, TASKS, fontsize=7); axes[0].invert_yaxis()
axes[1].set_xlabel("difference in mean test score over 10 seeds (bars: 95% interval; filled: interval excludes 0)")
fig.tight_layout(w_pad=1.0); fig.savefig(FIG / "nt_paired.pdf"); plt.close(fig)
