#!/usr/bin/env python3
"""Trim Qwen3-4B down to the most recent 10 trials per condition.
Leaves every other model untouched. Drops the oldest 3 per condition
for 4B (the earlier pilot runs), based on run_start timestamp.
"""
import json
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "results.jsonl"

records = [json.loads(l) for l in open(path)]

by_key = defaultdict(list)
for r in records:
    by_key[(r["model"], r["condition"])].append(r)

kept = []
dropped = 0
for (model, cond), recs in by_key.items():
    if model == "Qwen/Qwen3-4B":
        recs.sort(key=lambda r: r["t"]["run_start"])
        drop_n = len(recs) - 10
        if drop_n > 0:
            dropped += drop_n
            recs = recs[drop_n:]  # keep the most recent 10, drop oldest
    kept.extend(recs)

kept.sort(key=lambda r: r["t"]["run_start"])

with open(path, "w") as f:
    for r in kept:
        f.write(json.dumps(r) + "\n")

print(f"kept {len(kept)} trials, dropped {dropped}", file=sys.stderr)
