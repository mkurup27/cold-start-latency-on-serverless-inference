#!/usr/bin/env python3
"""
plot_track_b.py -- Track B figures from tracka_v3 samples.

  tail      Target-model TTFT tail: share of probes slower than x, log-log.
            p50 / p90 / p99 marked. (Article Figure 5.)
  incident  Control vs target TTFT by hour of one UTC day, log y. Control
            probes that returned no first token are drawn at the top edge so
            stalls are visible rather than silently dropped. (Figure 6.)

Usage:
  python3 analysis/plot_track_b.py data/run.jsonl tail --out figures/fig_ttft_tail.png
  python3 analysis/plot_track_b.py data/run.jsonl incident --day 2026-08-15 \
      --out figures/fig_incident.png
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(paths):
    rows = []
    for path in paths:
        with open(path) as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    # Same exclusion as analyze_v3.py: a target 404 measured nothing.
    return [r for r in rows if (r.get("target") or {}).get("status") != 404]


def pct(vals, q):
    s = sorted(vals)
    return s[min(int(round(q * (len(s) - 1))), len(s) - 1)]


def model_name(rows, key):
    for r in rows:
        name = (r.get(key) or {}).get("model")
        if name:
            return name
    return key


def plot_tail(rows, out):
    ttfts = sorted(r["target"]["ttft_s"] for r in rows if r.get("ok"))
    n = len(ttfts)
    exceed = [1.0 - i / n for i in range(n)]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.step(ttfts, exceed, where="post", color="#0069ff", linewidth=1.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for label, q in (("p50", 0.50), ("p90", 0.90), ("p99", 0.99)):
        x = pct(ttfts, q)
        ax.axvline(x, color="#888", linestyle="--", linewidth=0.8)
        ax.annotate(f"{label} {x:.2f}s", (x, 1.0 - q), xytext=(4, 4),
                    textcoords="offset points", fontsize=9)
    ax.annotate(f"max {ttfts[-1]:.2f}s", (ttfts[-1], 1.0 / n),
                xytext=(-60, 8), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Target-model TTFT (s, log scale)")
    ax.set_ylabel("Share of probes slower than x (log scale)")
    ax.set_title(f"{model_name(rows, 'target')}: TTFT tail on pooled "
                 f"serverless (n={n})")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def plot_incident(rows, day, out):
    rs = [r for r in rows if r["timestamp"].startswith(day)]
    if not rs:
        raise SystemExit(f"no samples on {day}")

    def hour(r):
        ts = r["timestamp"]
        return int(ts[11:13]) + int(ts[14:16]) / 60.0

    ctrl_ok = [(hour(r), r["control"]["ttft_s"]) for r in rs
               if (r.get("control") or {}).get("ttft_s") is not None]
    ctrl_fail = [hour(r) for r in rs
                 if r.get("control") and r["control"].get("ttft_s") is None]
    tgt = [(hour(r), r["target"]["ttft_s"]) for r in rs
           if (r.get("target") or {}).get("ttft_s") is not None]

    top = max([v for _, v in ctrl_ok + tgt] + [1.0]) * 1.6
    fig, ax = plt.subplots(figsize=(9, 5))
    if ctrl_ok:
        ax.scatter(*zip(*ctrl_ok), s=12, color="#e5484d",
                   label=f"control ({model_name(rows, 'control')})")
    if ctrl_fail:
        ax.scatter(ctrl_fail, [top] * len(ctrl_fail), s=18, marker="x",
                   color="#e5484d",
                   label=f"control, no first token (n={len(ctrl_fail)})")
    if tgt:
        ax.scatter(*zip(*tgt), s=12, color="#0069ff",
                   label=f"target ({model_name(rows, 'target')})")
    ax.set_yscale("log")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel(f"Hour of {day} (UTC)")
    ax.set_ylabel("TTFT (s, log scale)")
    ax.set_title(f"Control vs target TTFT by hour, {day}")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3,
              fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", nargs="+")
    ap.add_argument("figure", choices=["tail", "incident"])
    ap.add_argument("--day", help="UTC day for the incident figure, YYYY-MM-DD")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = load(args.samples)
    if args.figure == "tail":
        plot_tail(rows, args.out)
    else:
        if not args.day:
            raise SystemExit("--day is required for the incident figure")
        plot_incident(rows, args.day, args.out)


if __name__ == "__main__":
    main()
