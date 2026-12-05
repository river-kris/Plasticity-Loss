"""
Compact, vector (PDF) figures for the report, sized for a two-column IEEE page.

    python analysis/report_figures.py

Writes figures/report_pmnist.pdf, report_breakout_shift.pdf, report_ksweep.pdf
(and .png previews) from the finished runs under runs/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from plot_runs import load_runs, smooth  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS, FIGS = ROOT / "runs", ROOT / "figures"
COL_W, PAGE_W = 3.5, 7.16  # IEEEtran column / text width in inches
SEG = 200_000

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

# One colour per mitigation, shared by every figure.
STYLE = {
    "none":           dict(color="#c0392b", label="none"),
    "fresh":          dict(color="#555555", label="fresh (re-init)", ls="--"),
    "l2":             dict(color="#e67e22", label="L2"),
    "shrink_perturb": dict(color="#27ae60", label="shrink & perturb"),
    "redo":           dict(color="#2c6fbb", label="ReDo"),
}
ORDER = ["none", "fresh", "l2", "shrink_perturb", "redo"]


def mitigation_of(group: str) -> str:
    for m in sorted(STYLE, key=len, reverse=True):
        if group.endswith("_" + m) or f"_{m}_" in group:
            return m
    raise ValueError(group)


def band(ax, df, metric, key, x_scale=1.0):
    """Mean +/- 95% CI across seeds of one metric for one mitigation."""
    d = df[df.metric == metric].pivot_table(index="step", columns="seed", values="value")
    mean, n = d.mean(axis=1), d.notna().sum(axis=1)
    ci = 1.96 * d.std(axis=1).fillna(0) / np.sqrt(n)
    x = d.index.values * x_scale
    st = STYLE[key]
    ax.plot(x, mean, color=st["color"], ls=st.get("ls", "-"), label=st["label"])
    ax.fill_between(x, mean - ci, mean + ci, color=st["color"], alpha=0.18, lw=0)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"saved figures/{name}.pdf")


def legend_row(fig, keys, y=1.0):
    handles = [plt.Line2D([], [], color=STYLE[k]["color"], ls=STYLE[k].get("ls", "-"),
                          label=STYLE[k]["label"]) for k in keys]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=len(keys),
               frameon=False, handlelength=1.6, columnspacing=1.0)


# --- permuted MNIST ----------------------------------------------------------
def fig_pmnist():
    df = smooth(load_runs(RUNS, "pmnist"), 5)
    panels = [("task_accuracy", "test accuracy", 100), ("dormant_fraction", "dormant fraction", 1),
              ("effective_rank", "effective rank", 1), ("weight_l2_norm", r"weight norm $\|\theta\|_2$", 1)]
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 2.6), sharex=True)
    for ax, (metric, title, scale) in zip(axes.flat, panels):
        for key in ORDER:
            sub = df[df.group == f"pmnist_{key}"].copy()
            sub["value"] *= scale
            band(ax, sub, metric, key)
        ax.set_title(title, pad=2)
    for ax in axes[1]:
        ax.set_xlabel("task")
    axes[0, 0].set_ylabel("%")
    legend_row(fig, ORDER)
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    save(fig, "report_pmnist")


# --- Breakout with channel-permutation shifts --------------------------------
def fig_breakout_shift():
    df = smooth(load_runs(RUNS, "breakout_shift_rr1"), 3)
    panels = [("train_return", "training return"), ("dormant_fraction", "dormant fraction"),
              ("srank", "srank"), ("weight_l2_norm", r"weight norm $\|\theta\|_2$")]
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 2.6), sharex=True)
    for ax, (metric, title) in zip(axes.flat, panels):
        for s in range(SEG, 2_000_000, SEG):
            ax.axvline(s / 1e6, color="0.85", lw=0.5, zorder=0)
        for key in ORDER:
            band(ax, df[df.group == f"breakout_shift_rr1_{key}"], metric, key, x_scale=1e-6)
        ax.set_title(title, pad=2)
    for ax in axes[1]:
        ax.set_xlabel("env steps (M)")
    legend_row(fig, ORDER)
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    save(fig, "report_breakout_shift")


# --- k-sweep: learning Asterix after k prior segments ------------------------
def k_runs():
    """One row per run: group info, Asterix return, diagnostics at the switch."""
    df = load_runs(RUNS, "kprior")
    rows = []
    for run_id, d in df.groupby("run_id"):
        group = d.group.iloc[0]
        k = int(group.rsplit("_k", 1)[1])
        start = k * SEG
        ret = d[(d.metric == "train_return") & (d.step > start)].sort_values("step").value
        at_switch = lambda m: d[(d.metric == m) & (d.step <= max(start, d.step.min()))] \
            .sort_values("step").value.iloc[-1] if k else np.nan  # noqa: E731
        rows.append(dict(run_id=run_id, group=group, k=k, rr=4 if "_rr4_" in group else 1,
                         mitigation=mitigation_of(group.rsplit("_k", 1)[0]),
                         ret=ret.iloc[-5:].mean(),  # last 50k of the 200k Asterix steps
                         wnorm=at_switch("weight_l2_norm"), dormant=at_switch("dormant_fraction")))
    return pd.DataFrame(rows)


def fig_ksweep():
    r = k_runs()
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 1.9), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))

    ax = axes[0]
    def curve(sub, color, label, marker):
        g = sub.groupby("k").ret.agg(["mean", "std", "count"])
        ci = 1.96 * g["std"] / np.sqrt(g["count"])
        xs = np.log2(g.index + 1)
        ax.errorbar(xs, g["mean"], yerr=ci, color=color, marker=marker, ms=3.5, capsize=2, label=label)
    curve(r[(r.rr == 1) & (r.mitigation == "none")], STYLE["none"]["color"], "none, replay ratio 1", "o")
    curve(r[(r.rr == 4) & (r.mitigation == "none")], "#8e44ad", "none, replay ratio 4", "s")
    for i, key in enumerate(["l2", "shrink_perturb", "redo"]):
        sub = r[(r.k == 8) & (r.mitigation == key)].ret
        ax.errorbar(np.log2(9) + 0.12 * (i + 1), sub.mean(), yerr=1.96 * sub.std() / np.sqrt(len(sub)),
                    color=STYLE[key]["color"], marker="D", ms=3.5, capsize=2, ls="none",
                    label=f"{STYLE[key]['label']} ($k$=8)")
    ax.set_xticks(np.log2(np.array([0, 1, 2, 4, 8]) + 1), ["0\n(fresh)", "1", "2", "4", "8"])
    ax.set_xlabel("prior segments $k$")
    ax.set_ylabel("Asterix return after 200k steps")
    ax.set_ylim(0.4, 3.7)
    ax.legend(frameon=False, loc="upper right", fontsize=5.5, handlelength=1.2, labelspacing=0.3)

    k8 = r[(r.k == 8) & (r.rr == 1)]
    for ax, col, xlabel in [(axes[1], "wnorm", r"weight norm at switch"),
                            (axes[2], "dormant", "dormant fraction at switch")]:
        for key in ["none", "l2", "shrink_perturb", "redo"]:
            sub = k8[k8.mitigation == key]
            ax.scatter(sub[col], sub.ret, s=12, color=STYLE[key]["color"], label=STYLE[key]["label"])
        rho, p = spearmanr(k8[col], k8.ret)
        ptxt = "$p$<0.001" if p < 0.001 else f"$p$={p:.2f}"
        ax.set_title(fr"Spearman $\rho$={rho:.2f} ({ptxt}), $k$=8", pad=2)
        ax.set_xlabel(xlabel)
        print(f"  ksweep {col}: rho={rho:.3f} p={p:.4f} n={len(k8)}")
    axes[1].set_ylabel("Asterix return")
    axes[1].legend(frameon=False, fontsize=5.8, handletextpad=0.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "report_ksweep")
    print(r.groupby(["rr", "mitigation", "k"]).ret.agg(["mean", "count"]).round(2))


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    fig_pmnist()
    fig_breakout_shift()
    fig_ksweep()
