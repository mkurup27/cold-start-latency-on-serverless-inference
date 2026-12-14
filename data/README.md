# Data

Per-trial records from both tracks. These back every number in the article.

## Files

- `final.jsonl` — Track A, one record per trial. 200 trials: 4 model sizes ×
  5 cache conditions × 10 repeats.
- `run.jsonl` — Track B, August 2026 (12–18 Aug, `alibaba-qwen3-32b` target,
  `llama3.3-70b-instruct` control). One record per probe cycle (control +
  target + repeat). 2,007 cycles: 178 returned HTTP 404 on 18–19 August as both
  models were retired, leaving 1,829 legitimate probes, of which 1,827 produced
  a usable target TTFT. `analyze_v3.py` excludes the 404s and prints their dates.
- `rerun-2026-12/` — Track B, December 2026 (3–10 Dec, `mistral-3-14B` target,
  `deepseek-v4.1-flash` control), harness 3.1, from BLR1.
  - `run.jsonl` — 2,016 cycles, all usable, sanitized.
  - `analysis.txt` — `analyze_v3.py` output for the full run, default settings.
  - `probe.log` — one line per cycle as printed by the harness.
  - `check.log` — hourly `--check-models` results (both models listed
    throughout; the check kept running until 14 Dec).
  - `summary-YYYY-MM-DD.txt` — the daily `analyze_v3.py` snapshot written at
    00:15 UTC. Each covers the data up to that moment, so the 4–10 Dec files
    are partial; the 11–14 Dec files repeat the complete run.
- `final_sample.jsonl` / `run_sample.jsonl` / `run_rerun_sample.jsonl` — a
  handful of records each, so you can see the schemas without loading the full
  files. December records add `harness_version`, `client_region`, and more
  rate-limit headers; they have no `cf-ray`, because the endpoint no longer
  returned one.

## Before committing

Run every raw file through `sanitize.py` first. It drops `resolved_ip`, `host`,
`base_url`, and scrubs any bearer token, API key, or DigitalOcean token
(`dop_v1_`, `doo_v1_`, `dor_v1_`) that leaked into an error string. Timing
fields are left untouched.

```bash
python3 sanitize.py run_raw.jsonl   > run.jsonl
python3 sanitize.py final_raw.jsonl > final.jsonl
```

Then read a few lines of the output by eye before `git add`. The repository's
`.gitignore` blocks `*_raw.jsonl` and `.env` files so the unsanitized originals
and any keys stay local.

## Regenerating from scratch

- Track B: run `track-b/tracka_v3.py` on a 5-minute cron for seven days, with
  an hourly `--check-models`. See the top-level README for the exact invocation.
- Track A: run `track-a/sweep.sh` once on a GPU Droplet. ~5-6 hours for the full
  200-trial matrix.

## Scope

Each Track B run is one week, one client region (BLR1), one target/control
pair, and the two runs reached the endpoint over different network paths.
Track A is a single H100 80GB, `vllm/vllm-openai:v0.26.0`. The numbers are
specific to those setups.
