#!/usr/bin/env python3
"""
parse_phases.py — turn a Docker-timestamped vLLM startup log into phase boundaries.

Input:  a log file produced by `docker logs -t <cid>` (RFC3339Nano prefix per line).
Output: JSON with an absolute timestamp for each phase marker vLLM emits, plus
        vLLM's own self-reported durations where it prints them.

Why Docker timestamps and not vLLM's own:
    vLLM logs "MM-DD HH:MM:SS" — no year, one-second resolution, and the clock is
    the container's. `docker logs -t` prefixes every line with an RFC3339Nano
    stamp from the daemon on the host, which is the same clock the harness uses
    for docker pull / container start / first request. One clock, ns resolution.

Marker line text moves between vLLM releases (e.g. `loader.py` became
`default_loader.py`; line numbers shift every release). Always run
`--selftest` and then `--verify <one real log>` after pinning a new image tag.
"""

import argparse
import json
import re
import sys
from datetime import datetime, timezone

# Docker's -t prefix: 2026-08-07T14:22:31.123456789Z <message>
DOCKER_TS = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z)\s?(?P<msg>.*)$")

# Ordered phase markers. Each entry:
#   key        stable name we report
#   pattern    regex matched against the message body (after the docker stamp)
#   value      optional named group holding vLLM's self-reported duration/size
#
# Patterns are deliberately anchored on stable prose, not on filenames or line
# numbers, because those churn between releases.
MARKERS = [
    ("weights_loaded",
     re.compile(r"Loading weights took (?P<secs>[\d.]+) seconds")),

    ("model_in_vram",
     re.compile(r"Model loading took (?P<gib>[\d.]+) GiB and (?P<secs>[\d.]+) seconds")),

    ("compile_cache_state",
     re.compile(r"(?P<state>torch\.compile cache is disabled|"
                r"Using cache directory: \S+ for vLLM's torch\.compile)")),

    ("dynamo_done",
     re.compile(r"Dynamo bytecode transform time: (?P<secs>[\d.]+) s")),

    ("compile_done",
     re.compile(r"torch\.compile takes (?P<secs>[\d.]+) s in total")),

    ("kv_cache_sized",
     re.compile(r"GPU KV cache size: (?P<tokens>[\d,]+) tokens")),

    ("graph_capture_done",
     re.compile(r"Graph capturing finished in (?P<secs>[\d.]+) secs?, took (?P<gib>[\d.]+) GiB")),

    ("engine_ready",
     re.compile(r"init engine \(profile, create kv cache, warmup model\) took (?P<secs>[\d.]+) seconds")),

    ("http_listening",
     re.compile(r"(Application startup complete|Uvicorn running on)")),
]

# Anything matching this is the first sign the Python process is alive and has
# finished importing torch/vllm. We take the FIRST log line of any kind as
# process_first_output, which is more robust than matching a banner.
BANNER = re.compile(r"(Initializing a V\d+ LLM engine|vLLM API server version|Starting vLLM)")


def parse_ts(s):
    # Python's fromisoformat handles nanoseconds poorly before 3.11; truncate to micro.
    head, frac = s[:-1].split(".")
    frac = (frac + "000000")[:6]
    return datetime.fromisoformat(f"{head}.{frac}").replace(tzinfo=timezone.utc)


def parse(lines):
    events = {}
    reported = {}
    first_ts = None

    for raw in lines:
        raw = raw.rstrip("\n")
        m = DOCKER_TS.match(raw)
        if not m:
            continue
        ts = parse_ts(m.group("ts"))
        msg = m.group("msg")

        if first_ts is None:
            first_ts = ts
            events["process_first_output"] = ts

        if "engine_banner" not in events and BANNER.search(msg):
            events["engine_banner"] = ts

        for key, pat in MARKERS:
            if key in events:
                continue  # first occurrence wins; rank-0 worker logs first
            hit = pat.search(msg)
            if hit:
                events[key] = ts
                gd = {k: v for k, v in hit.groupdict().items() if v is not None}
                if gd:
                    reported[key] = gd

    return events, reported


def to_output(events, reported, t_zero=None):
    """t_zero: RFC3339 string for docker-pull start, so offsets are absolute."""
    base = parse_ts(t_zero) if t_zero else events.get("process_first_output")
    out = {"markers": {}, "vllm_reported": reported}
    for k, v in events.items():
        out["markers"][k] = {
            "abs": v.isoformat().replace("+00:00", "Z"),
            "offset_s": round((v - base).total_seconds(), 4) if base else None,
        }

    # Derived spans. Each is (name, start_marker, end_marker).
    spans = [
        ("runtime_init", "process_first_output", "engine_banner"),
        ("weight_load", "engine_banner", "model_in_vram"),
        ("compile", "model_in_vram", "compile_done"),
        ("kv_alloc", "compile_done", "kv_cache_sized"),
        ("graph_capture", "kv_cache_sized", "graph_capture_done"),
        ("post_capture_to_listen", "graph_capture_done", "http_listening"),
    ]
    derived = {}
    for name, a, b in spans:
        if a in events and b in events:
            derived[name] = round((events[b] - events[a]).total_seconds(), 4)
    out["derived_spans_s"] = derived
    return out


SELFTEST = """\
2026-08-07T14:22:31.100000000Z INFO 08-07 14:22:31 [core.py:71] Initializing a V1 LLM engine (v0.26.0)
2026-08-07T14:22:34.000000000Z INFO 08-07 14:22:34 [default_loader.py:267] Loading weights took 2.90 seconds
2026-08-07T14:22:34.200000000Z INFO 08-07 14:22:34 [gpu_model_runner.py:2653] Model loading took 16.7803 GiB and 3.058941 seconds
2026-08-07T14:22:48.000000000Z INFO 08-07 14:22:48 [backends.py:546] vLLM's torch.compile cache is disabled.
2026-08-07T14:22:48.100000000Z INFO 08-07 14:22:48 [backends.py:559] Dynamo bytecode transform time: 6.11 s
2026-08-07T14:23:09.000000000Z INFO 08-07 14:23:09 [monitor.py:34] torch.compile takes 26.87 s in total
2026-08-07T14:23:11.000000000Z INFO 08-07 14:23:11 [gpu_worker.py:298] Available KV cache memory: 39.93 GiB
2026-08-07T14:23:11.400000000Z INFO 08-07 14:23:11 [kv_cache_utils.py:1087] GPU KV cache size: 290,736 tokens
2026-08-07T14:23:28.000000000Z INFO 08-07 14:23:28 [gpu_model_runner.py:1608] Graph capturing finished in 17 secs, took 0.48 GiB
2026-08-07T14:23:28.500000000Z INFO 08-07 14:23:28 [core.py:162] init engine (profile, create kv cache, warmup model) took 34.11 seconds
2026-08-07T14:23:29.000000000Z INFO:     Application startup complete.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logfile", nargs="?", help="output of `docker logs -t <cid>`")
    ap.add_argument("--t-zero", help="RFC3339Nano timestamp of docker-pull start")
    ap.add_argument("--selftest", action="store_true",
                    help="parse a built-in fixture of real vLLM log lines")
    ap.add_argument("--verify", action="store_true",
                    help="print which markers did NOT match (run this on a real log "
                         "after changing image tag)")
    args = ap.parse_args()

    if args.selftest:
        lines = SELFTEST.splitlines()
    elif args.logfile:
        with open(args.logfile) as fh:
            lines = fh.readlines()
    else:
        lines = sys.stdin.readlines()

    events, reported = parse(lines)

    if args.verify:
        missing = [k for k, _ in MARKERS if k not in events]
        missing += [k for k in ("process_first_output", "engine_banner") if k not in events]
        print(json.dumps({"matched": sorted(events), "MISSING": missing}, indent=2))
        return 1 if missing else 0

    print(json.dumps(to_output(events, reported, args.t_zero), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
