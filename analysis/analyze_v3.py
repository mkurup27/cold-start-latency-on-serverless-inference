#!/usr/bin/env python3
"""
analyze_v3.py -- tail analysis and spike attribution for tracka_v3 samples.

The headline number here is NOT the median. On a pooled platform the median is
just "the pool was warm", which it almost always is. The question is the TAIL:
how often does a user hit something slow, and how slow.

Every spike is classified against the four discriminators the harness records.
The classification constrains what a spike could be; it does not prove what it
was. Language in the output is deliberately hedged ("consistent with") and
should stay that way in the article.

Usage:
  python3 analyze_v3.py samples.jsonl
  python3 analyze_v3.py samples.jsonl --spike-threshold 3.0
"""

import argparse
import json
import statistics as st
from collections import Counter, defaultdict


def pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    idx = min(int(round(q * (len(s) - 1))), len(s) - 1)
    return s[idx]


def classify(rec, baseline_ttft, baseline_itl, baseline_ctrl, threshold):
    """Constrain what a target-TTFT spike could be.

    Returns (label, reason). Order matters: cheaper explanations are ruled out
    before the interesting one is reached.

    baseline_ctrl is the CONTROL model's own median. The control is usually a
    different model from the target and will have a different baseline TTFT --
    e.g. a 70B dense control is slower than a 32B target even when both are
    perfectly warm. Comparing the control against the target's baseline would
    mislabel healthy samples as platform_wide.
    """
    tgt = rec.get("target") or {}
    ttft = tgt.get("ttft_s")
    if ttft is None:
        return "error", tgt.get("error") or "no first token"

    if baseline_ttft and ttft < baseline_ttft * threshold:
        return "normal", ""

    conn = rec.get("connect") or {}
    setup = sum(v for v in (conn.get("dns_s"), conn.get("tcp_s"),
                            conn.get("tls_s")) if v is not None)
    if setup > 0.5 * ttft:
        return "client_setup", f"dns+tcp+tls={setup:.2f}s of {ttft:.2f}s"

    ctrl = (rec.get("control") or {}).get("ttft_s")
    if ctrl is not None and baseline_ctrl and ctrl >= baseline_ctrl * threshold:
        return "platform_wide", (f"control model also slow ({ctrl:.2f}s vs "
                                 f"{baseline_ctrl:.2f}s baseline)")

    itl = tgt.get("itl_median_s")
    if itl is not None and baseline_itl and itl >= baseline_itl * threshold:
        return "congestion", (f"inter-token latency also degraded "
                              f"({itl*1000:.0f}ms vs {baseline_itl*1000:.0f}ms baseline)")

    rpt = (rec.get("target_repeat") or {}).get("ttft_s")
    if rpt is not None and baseline_ttft and rpt >= baseline_ttft * threshold:
        return "sustained", (f"immediate repeat also slow ({rpt:.2f}s) -- "
                             f"not a one-off warm-up")

    detail = []
    if ctrl is not None:
        detail.append(f"control normal ({ctrl:.2f}s)")
    if itl is not None:
        detail.append(f"ITL normal ({itl*1000:.0f}ms)")
    if rpt is not None:
        detail.append(f"repeat fast ({rpt:.2f}s)")
    return "cold_start_candidate", "; ".join(detail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", nargs="+")
    ap.add_argument("--spike-threshold", type=float, default=3.0,
                    help="Multiple of the median that counts as a spike")
    ap.add_argument("--show", type=int, default=15,
                    help="How many spikes to list individually")
    ap.add_argument("--baseline", choices=["rolling", "global"],
                    default="rolling",
                    help="rolling (default) compares each sample against its "
                         "temporal neighbours, which controls for diurnal drift "
                         "in pool load. global uses one median for the whole "
                         "run -- simpler, but over days it mixes peak and "
                         "off-peak and blunts the congestion test.")
    ap.add_argument("--baseline-window", type=int, default=21,
                    help="Samples in the rolling window (odd number, centred)")
    ap.add_argument("--slow-s", type=float, default=10.0,
                    help="Per-day summary: TTFT above this counts as slow")
    ap.add_argument("--slots-per-day", type=int, default=288,
                    help="Expected probes per day (288 = every 5 minutes)")
    args = ap.parse_args()

    rows = []
    for path in args.samples:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

    # A 404 on the target means the model ID was not served (typo, scope, or
    # retirement), so the probe never measured anything. Exclude it from both
    # usable and failed, but report when it happened: a block of 404s at the
    # end of a run is a retirement, not a setup error.
    invalid = [r for r in rows if (r.get("target") or {}).get("status") == 404]
    rows = [r for r in rows if (r.get("target") or {}).get("status") != 404]
    if invalid:
        by_day = Counter(r["timestamp"][:10] for r in invalid)
        print(f"excluded: {len(invalid)} target-404 probes (model not served)  "
              + "  ".join(f"{d}:{n}" for d, n in sorted(by_day.items())))
        print(f"          first {min(r['timestamp'] for r in invalid)[:19]}  "
              f"last {max(r['timestamp'] for r in invalid)[:19]}")

    ok = [r for r in rows if r.get("ok")]
    failed = [r for r in rows if not r.get("ok")]

    print(f"samples: {len(rows)} legitimate, {len(ok)} usable, "
          f"{len(failed)} failed")
    if failed:
        errs = Counter((r.get("target") or {}).get("error", "?")[:60]
                       for r in failed)
        for err, n in errs.most_common(5):
            print(f"    {n:4d}  {err}")
    if not ok:
        raise SystemExit("no usable samples")

    span_start = min(r["timestamp"] for r in ok)
    span_end = max(r["timestamp"] for r in ok)
    print(f"window:  {span_start}  ->  {span_end}")

    ttfts = [r["target"]["ttft_s"] for r in ok]
    itls = [r["target"]["itl_median_s"] for r in ok
            if r["target"].get("itl_median_s") is not None]
    base_ttft = st.median(ttfts)
    base_itl = st.median(itls) if itls else None

    def local_median(seq, i, w):
        """Median of the w samples centred on i, excluding i itself so a
        spike cannot raise its own baseline."""
        half = w // 2
        lo, hi = max(0, i - half), min(len(seq), i + half + 1)
        neighbours = [v for j, v in enumerate(seq[lo:hi], start=lo)
                      if j != i and v is not None]
        return st.median(neighbours) if neighbours else None

    print(f"\n=== target TTFT distribution  (n={len(ttfts)})")
    for label, q in [("p50", 0.50), ("p90", 0.90), ("p95", 0.95),
                     ("p99", 0.99)]:
        print(f"  {label}  {pct(ttfts, q):8.3f}s")
    print(f"  max  {max(ttfts):8.3f}s")
    print(f"  min  {min(ttfts):8.3f}s")
    if base_itl:
        print(f"\n  baseline inter-token latency: {base_itl*1000:.1f} ms")

    ctrl = [r["control"]["ttft_s"] for r in ok
            if (r.get("control") or {}).get("ttft_s") is not None]
    base_ctrl = st.median(ctrl) if ctrl else None
    if ctrl:
        print(f"\n=== control model TTFT  (n={len(ctrl)})")
        print(f"  p50 {pct(ctrl,0.5):.3f}s   p99 {pct(ctrl,0.99):.3f}s   "
              f"max {max(ctrl):.3f}s")

    print(f"\n=== per day (UTC)  slots = probes recorded / {args.slots_per_day}; "
          f"slow = TTFT > {args.slow_s:g}s")
    print("  fail = probes with no first token. slow% is over probes that "
          "returned one, so a\n  day with many failures understates how bad "
          "it was: read the two together.")
    print(f"  {'day':10s}  {'slots':>9s}  "
          f"{'ctrl n':>6s} {'fail':>4s} {'slow%':>6s} {'peak':>8s}  "
          f"{'tgt n':>6s} {'fail':>4s} {'slow%':>6s} {'peak':>8s}")
    days = defaultdict(list)
    for r in rows:
        days[r["timestamp"][:10]].append(r)
    for day in sorted(days):
        rs = days[day]
        cells = []
        for key in ("control", "target"):
            probed = [r[key] for r in rs if r.get(key)]
            v = [p["ttft_s"] for p in probed if p.get("ttft_s") is not None]
            nfail = len(probed) - len(v)
            if v:
                slow = 100.0 * sum(1 for x in v if x > args.slow_s) / len(v)
                cells.append(f"{len(v):6d} {nfail:4d} {slow:5.1f}% "
                             f"{max(v):7.2f}s")
            else:
                cells.append(f"{0:6d} {nfail:4d} {'-':>6s} {'-':>8s}")
        print(f"  {day}  {len(rs):4d}/{args.slots_per_day:<4d}  "
              f"{cells[0]}  {cells[1]}")

    print(f"\n=== spike classification  (spike = TTFT >= "
          f"{args.spike_threshold}x baseline; {args.baseline} baseline"
          + (f", window={args.baseline_window}" if args.baseline == "rolling"
             else "") + ")")
    if itls:
        spread = max(itls) / min(itls) if min(itls) > 0 else float("inf")
        print(f"  ITL baseline spread across the run: {min(itls)*1000:.1f}-"
              f"{max(itls)*1000:.1f} ms ({spread:.1f}x)")
        if spread > 4:
            print("  ^ wide. The congestion discriminator is blunt at this "
                  "spread; prefer the rolling baseline and treat congestion "
                  "labels as weak evidence.")
    labels = Counter()
    spikes = []
    ok_sorted = sorted(ok, key=lambda r: r["timestamp"])
    seq_ttft = [r["target"]["ttft_s"] for r in ok_sorted]
    seq_itl = [r["target"].get("itl_median_s") for r in ok_sorted]
    for i, r in enumerate(ok_sorted):
        if args.baseline == "rolling":
            b_ttft = local_median(seq_ttft, i, args.baseline_window) or base_ttft
            b_itl = local_median(seq_itl, i, args.baseline_window) or base_itl
        else:
            b_ttft, b_itl = base_ttft, base_itl
        label, reason = classify(r, b_ttft, b_itl, base_ctrl,
                                 args.spike_threshold)
        labels[label] += 1
        if label != "normal":
            spikes.append((r["target"]["ttft_s"], r["timestamp"], label, reason))

    for label, n in labels.most_common():
        share = 100.0 * n / len(ok)
        print(f"  {label:22s} {n:5d}  ({share:5.2f}%)")

    if spikes:
        spikes.sort(reverse=True)
        print(f"\n=== largest {min(args.show, len(spikes))} non-normal samples")
        for ttft, ts, label, reason in spikes[:args.show]:
            print(f"  {ttft:8.2f}s  {ts[:19]}  {label}")
            if reason:
                print(f"            {reason}")

    if failed:
        print(f"\n=== failed samples: {len(failed)}")
        print("  A pool scale-up that outlasts a gateway timeout reaches the")
        print("  user as an ERROR, not as latency. Long-duration failures")
        print("  belong in the cold-start discussion, not in a dropped-rows")
        print("  footnote. Durations below:")
        for r in failed:
            t = r.get("target") or {}
            c = (r.get("control") or {}).get("ttft_s")
            print(f"    {r['timestamp'][:19]}  total={t.get('total_s')}s  "
                  f"status={t.get('status')}  control={c}  "
                  f"{str(t.get('error'))[:60]}")

    cands = [s for s in spikes if s[2] == "cold_start_candidate"]
    print(f"\n=== cold-start candidates: {len(cands)} of {len(ok)} samples "
          f"({100.0*len(cands)/len(ok):.2f}%)")
    if cands:
        vals = [c[0] for c in cands]
        print(f"  median {st.median(vals):.2f}s   max {max(vals):.2f}s")
        byhour = defaultdict(int)
        for _, ts, _, _ in cands:
            byhour[int(ts[11:13])] += 1
        print("  by hour (UTC): " +
              " ".join(f"{h:02d}:{n}" for h, n in sorted(byhour.items())))
    print("\n  These are samples where a target-model TTFT spike survived all")
    print("  four discriminators. That is consistent with a pool scale-up /")
    print("  model load, but is not proof of one. Report as 'consistent with'.")


if __name__ == "__main__":
    main()
