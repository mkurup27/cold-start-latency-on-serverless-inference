# Data

Per-trial records from both tracks. These back every number in the article.

## Files

- `run.jsonl` — Track B, one record per probe cycle (target + control + repeat).
  1,829 legitimate probes over seven days; 1,827 produced a usable target TTFT.
- `final.jsonl` — Track A, one record per trial. 200 trials: 4 model sizes ×
  5 cache conditions × 10 repeats.
- `run_sample.jsonl` / `final_sample.jsonl` — a handful of records each, so you
  can see the schema without loading the full files.

## Before committing

Run every raw file through `sanitize.py` first. It drops `resolved_ip`, `host`,
`base_url`, and scrubs any bearer token or API key that leaked into an error
string. Timing fields are left untouched.

```bash
python3 sanitize.py run_raw.jsonl   > run.jsonl
python3 sanitize.py final_raw.jsonl > final.jsonl
```

Then read a few lines of the output by eye before `git add`. The `.gitignore`
blocks `*_raw.jsonl` and `.env` so the unsanitized originals and any keys stay
local.

## Regenerating from scratch

- Track B: run `track-b/tracka_v3.py` on a 5-minute cron for seven days. See the
  top-level README for the exact invocation.
- Track A: run `track-a/sweep.sh` once on a GPU Droplet. ~5-6 hours for the full
  200-trial matrix.

## Scope

Track B is one week, one client region, one target/control pair
(`alibaba-qwen3-32b` vs `llama3.3-70b-instruct`). Track A is a single H100 80GB,
`vllm/vllm-openai:v0.26.0`. The numbers are specific to those setups.
