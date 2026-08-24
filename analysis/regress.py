#!/usr/bin/env python3
"""
regress.py — re-run the weight-load-vs-size OLS with control over which
conditions are pooled.

analyze.py pools ALL conditions. C3/C4 mount the compile-cache volume, which
adds a fixed ~2.9s to the engine_banner -> model_in_vram span (in worker/device
init, before any weight file is read). Pooling them inflates the INTERCEPT --
the "fixed cost" headline number -- with an artifact of the harness, not of
model loading.

This prints the fit for several condition subsets so the difference is visible.

Usage:
  python3 regress.py results.jsonl
  python3 regress.py results.jsonl --conds C0 C1 C2
"""

import argparse
import json
import statistics as st
from collections import defaultdict


def ols(pts):
    """pts: list of (gib, seconds). Returns (intercept, slope, r2, n)."""
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx, my = st.mean(xs), st.mean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return intercept, slope, r2, len(pts)


def collect(rows, conds):
    pts = []
    for r in rows:
        if not r.get("ok"):
            continue
        if conds and r["condition"] not in conds:
            continue
        gib = r.get("sizes", {}).get("weights_bytes_on_disk")
        span = r.get("vllm", {}).get("derived_spans_s", {}).get("weight_load")
        reported = (r.get("vllm", {}).get("vllm_reported", {})
                     .get("weights_loaded", {}).get("secs"))
        if gib and span:
            pts.append((gib / 2**30, span,
                        float(reported) if reported else None,
                        r["model"], r["condition"]))
    return pts


def report(label, pts, use_reported=False):
    if not pts:
        print(f"  {label:26s}  (no data)")
        return
    idx = 2 if use_reported else 1
    fit_pts = [(p[0], p[idx]) for p in pts if p[idx] is not None]
    fit = ols(fit_pts)
    if not fit:
        print(f"  {label:26s}  (insufficient points)")
        return
    intercept, slope, r2, n = fit
    print(f"  {label:26s}  {intercept:6.2f}s fixed  + {slope:5.2f}s/GiB   "
          f"R²={r2:.3f}  n={n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--conds", nargs="*", default=None,
                    help="Restrict to these conditions (default: show all subsets)")
    args = ap.parse_args()

    rows = []
    for path in args.results:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

    if args.conds:
        pts = collect(rows, set(args.conds))
        print(f"\n=== OLS: weight-load span vs model size  [conds: "
              f"{','.join(sorted(args.conds))}]\n")
        report("span (engine->vram)", pts)
        report("vLLM self-reported", pts, use_reported=True)
        print()
        return

    unmounted = {"C0", "C1", "C2"}
    mounted = {"C3", "C4"}

    print("\n=== Per-model medians, split by whether compile-cache was mounted\n")
    print(f"  {'model':22s} {'GiB':>6s}  {'unmounted':>10s} {'mounted':>10s} "
          f"{'delta':>7s}   {'self-rep':>9s}")
    all_pts = collect(rows, None)
    by_model = defaultdict(lambda: {"un": [], "mo": [], "rep": []})
    for gib, span, rep, model, cond in all_pts:
        key = "un" if cond in unmounted else "mo"
        by_model[model][key].append(span)
        by_model[model]["gib"] = gib
        if rep is not None:
            by_model[model]["rep"].append(rep)

    for model in sorted(by_model, key=lambda m: by_model[m]["gib"]):
        d = by_model[model]
        un = st.median(d["un"]) if d["un"] else float("nan")
        mo = st.median(d["mo"]) if d["mo"] else float("nan")
        rep = st.median(d["rep"]) if d["rep"] else float("nan")
        print(f"  {model:22s} {d['gib']:6.2f}  {un:10.2f} {mo:10.2f} "
              f"{mo-un:+7.2f}   {rep:9.2f}")

    print("\n=== OLS fits: load_time ~ fixed + per-GiB\n")
    report("ALL conds (analyze.py)", all_pts)
    report("C0-C2 only (unmounted)", collect(rows, unmounted))
    report("C3-C4 only (mounted)", collect(rows, mounted))
    print()
    report("vLLM self-reported, all", all_pts, use_reported=True)
    report("vLLM self-rep, C0-C2", collect(rows, unmounted), use_reported=True)
    print("\n  The self-reported fit excludes worker/device init entirely and is")
    print("  the cleanest estimate of actual disk->VRAM cost.\n")


if __name__ == "__main__":
    main()
