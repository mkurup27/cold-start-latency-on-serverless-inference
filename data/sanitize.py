#!/usr/bin/env python3
"""
sanitize.py -- strip anything sensitive from raw run data before publishing.

The raw JSONL from the harness can carry things you don't want in a public repo:
Authorization headers echoed into error strings, the resolved edge IP of the
endpoint, the host name of the box you ran from. This rewrites records with
those fields removed or coarsened, and leaves the timing data (the point of the
whole exercise) untouched.

Usage:
    python3 sanitize.py run_raw.jsonl        > run.jsonl
    python3 sanitize.py final_raw.jsonl      > final.jsonl

Run it, then eyeball the output before committing. Never commit the *_raw files;
.gitignore blocks them by default.
"""

import json
import re
import sys

# keys whose values are dropped entirely wherever they appear
DROP_KEYS = {"resolved_ip", "host", "base_url", "authorization", "api_key"}

# regexes scrubbed from any string value (bearer tokens, obvious keys)
SCRUB = [
    (re.compile(r"Bearer\s+[A-Za-z0-9._\-]+"), "Bearer [REDACTED]"),
    (re.compile(r"sk-[A-Za-z0-9]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"do[opr]_v1_[A-Za-z0-9]+"), "[REDACTED_TOKEN]"),
]


def clean_str(s):
    for pat, repl in SCRUB:
        s = pat.sub(repl, s)
    return s


def clean(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k.lower() in DROP_KEYS:
                continue
            out[k] = clean(v)
        return out
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, str):
        return clean_str(obj)
    return obj


def main():
    if len(sys.argv) != 2:
        print("usage: python3 sanitize.py <raw.jsonl>", file=sys.stderr)
        sys.exit(2)
    n = 0
    with open(sys.argv[1]) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            print(json.dumps(clean(json.loads(line))))
            n += 1
    print(f"sanitized {n} records", file=sys.stderr)


if __name__ == "__main__":
    main()
