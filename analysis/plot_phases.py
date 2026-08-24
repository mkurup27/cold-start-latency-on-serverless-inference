#!/usr/bin/env python3
"""
plot_phases.py -- stacked bar per condition, phases 2-6, medians with p90 marker.

Reads the merged results file (one JSON record per line, as written by
coldstart.py) and produces the figure described in section 10 of the runbook.

Usage:
  python3 plot_phases.py final.jsonl
  python3 plot_phases.py final.jsonl --model Qwen/Qwen3-8B --out fig.svg
  python3 plot_phases.py final.jsonl --all-models --out fig_grid.png

Notes:
  Phase 1 (control-plane scheduling: request -> instance assigned) is NOT
  measured here and cannot be measured from inside the box. The totals below
  are phases 2-6 only. This caveat is rendered into the figure caption on
  purpose -- a reader looking at the chart will otherwise assume the bar is
  the whole cold start.
"""

import argparse
import json
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# (span key in record["spans_s"], legend label, colour)
PHASES = [
    ("p2_image_pull",       "2  image pull",              "#4C6EF5"),
    ("p3a_container_start", "3a container start",         "#15AABF"),
    ("p3b_runtime_init",    "3b runtime + CUDA init",     "#40C057"),
    ("p4_to_p5_engine",     "4-5 engine (load/compile/capture)", "#FAB005"),
    ("p6_ready_to_served",  "6  ready -> first token",    "#FA5252"),
]

TOTAL_KEY = "total_pull_to_served"
CONDITION_ORDER = ["C0", "C1", "C2", "C3", "C4"]

CONDITION_SUBTITLE = {
    "C0": "everything cold",
    "C1": "image warm",
    "C2": "+ weights warm",
    "C3": "+ compile cache",
    "C4": "+ page cache",
}


def load(paths):
    rows = []
    for path in paths:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return [r for r in rows if r.get("ok")]


def pct(vals, q):
    """Nearest-rank percentile, matching analyze.py's convention."""
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    idx = min(int(round(q * (len(s) - 1))), len(s) - 1)
    return s[idx]


def summarise(rows, model):
    """-> {cond: {"phases": [medians...], "total_p90": x, "n": n}}"""
    by_cond = defaultdict(list)
    for r in rows:
        if r["model"] == model:
            by_cond[r["condition"]].append(r)

    out = {}
    for cond, recs in by_cond.items():
        spans = [r.get("spans_s", {}) for r in recs]
        medians = []
        for key, _, _ in PHASES:
            vals = [s[key] for s in spans if s.get(key) is not None]
            medians.append(st.median(vals) if vals else 0.0)
        totals = [s[TOTAL_KEY] for s in spans if s.get(TOTAL_KEY) is not None]
        out[cond] = {
            "phases": medians,
            "total_median": st.median(totals) if totals else 0.0,
            "total_p90": pct(totals, 0.90) if totals else 0.0,
            "n": len(recs),
        }
    return out


def draw(ax, summary, model, show_ylabel=True):
    conds = [c for c in CONDITION_ORDER if c in summary]
    x = range(len(conds))
    bottoms = [0.0] * len(conds)

    for i, (key, label, colour) in enumerate(PHASES):
        heights = [summary[c]["phases"][i] for c in conds]
        ax.bar(x, heights, bottom=bottoms, color=colour, width=0.62,
               edgecolor="white", linewidth=0.6, label=label, zorder=2)
        bottoms = [b + h for b, h in zip(bottoms, heights)]

    # p90 as an error marker above the stack
    for xi, c in zip(x, conds):
        med = summary[c]["total_median"]
        p90 = summary[c]["total_p90"]
        if p90 > med:
            ax.vlines(xi, med, p90, color="#212529", linewidth=1.3, zorder=3)
            ax.hlines(p90, xi - 0.14, xi + 0.14, color="#212529",
                      linewidth=1.3, zorder=3)
        ax.text(xi, max(p90, med) + max(bottoms) * 0.025, f"{med:.0f}s",
                ha="center", va="bottom", fontsize=9.5, fontweight="600",
                color="#212529", zorder=4)

    labels = [f"{c}\n{CONDITION_SUBTITLE.get(c, '')}" for c in conds]
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title(f"{model}   (n={summary[conds[0]]['n']} per condition)",
                 fontsize=11, pad=10)
    if show_ylabel:
        ax.set_ylabel("seconds (phases 2-6 only)", fontsize=10)
    ax.set_ylim(0, max(bottoms) * 1.16)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


CAPTION = ("Bars are medians of phases 2-6; the tick above each bar marks p90 of the total. "
           "Phase 1 (control-plane scheduling) is not observable from inside the instance "
           "and is NOT included -- these totals are not the whole cold start.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--model", default=None,
                    help="Single model to plot (default: largest available)")
    ap.add_argument("--all-models", action="store_true",
                    help="2x2 grid of every model found")
    ap.add_argument("--out", default="phases.png")
    args = ap.parse_args()

    rows = load(args.results)
    if not rows:
        raise SystemExit("no successful trials found")

    models = sorted({r["model"] for r in rows},
                    key=lambda m: st.median(
                        [r["sizes"]["image_bytes"] for r in rows if r["model"] == m]
                    ) if any(r["model"] == m and r.get("sizes", {}).get("image_bytes")
                             for r in rows) else 0)
    # order by name as a stable fallback
    models = sorted({r["model"] for r in rows})

    if args.all_models:
        n = len(models)
        ncol = 2 if n > 1 else 1
        nrow = (n + ncol - 1) // ncol
        fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.6 * nrow))
        axes = axes.flatten() if n > 1 else [axes]
        for ax, model in zip(axes, models):
            draw(ax, summarise(rows, model), model,
                 show_ylabel=(list(axes).index(ax) % ncol == 0))
        for ax in axes[len(models):]:
            ax.set_visible(False)
    else:
        model = args.model or models[-1]
        fig, ax = plt.subplots(figsize=(7.4, 5.2))
        draw(ax, summarise(rows, model), model)
        axes = [ax]

    fig.suptitle("vLLM cold start decomposition by cache condition",
                 fontsize=13, fontweight="600", y=0.985)
    fig.tight_layout(rect=(0, 0.17, 1, 0.96))

    handles = [Patch(facecolor=c, label=l) for _, l, c in PHASES]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.085))
    fig.text(0.5, 0.055, CAPTION, ha="center", va="top", fontsize=8.2,
             color="#495057", wrap=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
