#!/usr/bin/env python3
"""
analyze.py — turn results.jsonl into the phase-breakdown table.

Reports MEDIAN and P90, never mean. Cold-start distributions are right-skewed
(one slow registry pull drags a mean somewhere no trial actually was), and the
tail is the part users notice.
"""

import argparse
import json
import statistics as st
from collections import defaultdict

SPANS = [
    ("p2_image_pull",       "2  image pull"),
    ("p3a_container_start", "3a container start"),
    ("p3b_runtime_init",    "3b runtime + CUDA init"),
    ("p4_to_p5_engine",     "4-5 engine (load/compile/capture)"),
    ("p6_ready_to_served",  "6  ready -> first token"),
    ("total_run_to_served", "-- total (run -> first token)"),
    ("total_pull_to_served", "-- total (pull -> first token)"),
]

# Finer breakdown, from vLLM's own log markers.
DERIVED = ["weight_load", "compile", "kv_alloc", "graph_capture",
           "post_capture_to_listen"]


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def fmt(v):
    return "  --  " if v is None else f"{v:6.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--min-n", type=int, default=5,
                    help="Suppress cells with fewer successful trials than this.")
    args = ap.parse_args()

    rows = []
    for path in args.results:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

    ok = [r for r in rows if r.get("ok")]
    print(f"trials: {len(rows)} total, {len(ok)} successful, "
          f"{len(rows)-len(ok)} failed\n")

    buckets = defaultdict(list)
    for r in ok:
        buckets[(r["model"], r["condition"])].append(r)

    for (model, cond) in sorted(buckets):
        trials = buckets[(model, cond)]
        n = len(trials)
        flag = "" if n >= args.min_n else f"   [LOW N — do not quote]"
        print(f"=== {model}  {cond}  n={n}{flag}")
        print(f"{'phase':38s} {'median':>7s} {'p90':>7s} {'min':>7s} {'max':>7s}")
        for key, label in SPANS:
            vals = [t["spans_s"][key] for t in trials
                    if t.get("spans_s", {}).get(key) is not None]
            if not vals:
                continue
            print(f"{label:38s} {fmt(st.median(vals))} {fmt(pct(vals,0.9))} "
                  f"{fmt(min(vals))} {fmt(max(vals))}")

        print(f"{'  -- from vLLM log markers --':38s}")
        for key in DERIVED:
            vals = [t["vllm"]["derived_spans_s"][key] for t in trials
                    if t.get("vllm", {}).get("derived_spans_s", {}).get(key) is not None]
            if not vals:
                continue
            print(f"{'    '+key:38s} {fmt(st.median(vals))} {fmt(pct(vals,0.9))} "
                  f"{fmt(min(vals))} {fmt(max(vals))}")

        # The gap nobody instruments: server says ready, user still waiting.
        gaps = [t["spans_s"]["p6_ready_to_served"] for t in trials
                if t.get("spans_s", {}).get("p6_ready_to_served") is not None]
        if gaps and st.median(gaps) > 1.0:
            print(f"    NOTE: median {st.median(gaps):.1f}s between /health 200 "
                  f"and first token — investigate before publishing.")
        print()

    # Weight-load vs bytes: separates fixed cost from per-GiB cost.
    print("=== weight load vs. model size (all conditions pooled)")
    pts = []
    for r in ok:
        b = r.get("sizes", {}).get("weights_bytes_on_disk")
        w = r.get("vllm", {}).get("derived_spans_s", {}).get("weight_load")
        if b and w:
            pts.append((b / 2**30, w, r["model"], r["condition"]))
    if len(pts) >= 4:
        for model in sorted({p[2] for p in pts}):
            sub = [p for p in pts if p[2] == model]
            print(f"  {model:22s} {sub[0][0]:6.2f} GiB   "
                  f"median load {st.median([p[1] for p in sub]):6.2f}s   n={len(sub)}")
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        mx, my = st.mean(xs), st.mean(ys)
        denom = sum((x-mx)**2 for x in xs)
        if denom > 0:
            slope = sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / denom
            print(f"\n  OLS: load_time ~ {my-slope*mx:.2f}s fixed "
                  f"+ {slope:.2f}s per GiB   (n={len(pts)})")
            print("  The intercept is cost that does NOT shrink with a smaller model.")
    else:
        print("  not enough points — need >=2 model sizes with successful trials")


if __name__ == "__main__":
    main()
