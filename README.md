# Cold-start latency measurement harness

Scripts and analysis behind the article *Cold Start Latency on Serverless
Inference: What's Actually Happening in Those Few Seconds*. Two independent
measurements, kept separate on purpose.

## Track A — white-box decomposition (`track-a/`)

Instruments a from-scratch vLLM deployment on a GPU Droplet and timestamps each
phase from container start to first token, by parsing vLLM's own startup log
lines. Run across model sizes and cache conditions to isolate where the time
goes.

- `coldstart.py` — runs one trial: clears the requested caches, starts the
  container, records phase timestamps, fires the first request, writes a JSON
  record.
- `clear_caches.sh` — implements the five cache conditions C0–C4 (image,
  weights, compile cache, OS page cache).
- `sweep.sh` — runs the randomized model × condition × repeat matrix.
- `parse_phases.py` — maps vLLM log lines to phase markers; run with `--verify`
  against a real log before sweeping, since marker wording drifts between vLLM
  versions.
- `analyze.py` — aggregates trials into the phase table.

Environment for the published run: `vllm/vllm-openai:v0.26.0`, single H100 80GB,
driver 580.173.02 / CUDA 13.0, Ubuntu 22.04.5. Models: Qwen3 0.6B / 1.7B / 4B /
8B. Ten trials per cell, 200 total.

## Track B — black-box observation (`track-b/`)

Samples a pooled serverless endpoint from the outside. You cannot *force* a cold
start on a pooled platform (there is no per-customer instance to idle), so this
samples continuously and characterizes the tail instead.

- `tracka_v3.py` — one probe cycle: times DNS/TCP/TLS separately, probes a
  popular control model and a low-traffic target model, splits TTFT from
  inter-token latency, and repeats each request to get a warm baseline. Run from
  cron every 5 minutes.

Reasoning-model note: the target counts `reasoning_content` tokens toward TTFT,
since a thinking token is still a generated token.

## Analysis (`analysis/`)

- `analyze_v3.py` — tail distribution and spike classification for Track B
  samples. Classifies each spike against the four discriminators (connection
  timing, control model, inter-token latency, immediate repeat) so a spike is
  labeled rather than assumed. Rolling baseline by default.
- `plot_phases.py` — stacked-bar phase figure from Track A results.
- `regress.py` — weight-load-vs-model-size regression, per condition.
- `trim_4b.py` — utility to rebalance an over-sampled cell.

## Data (`data/`)

`run.jsonl` (Track B) and `final.jsonl` (Track A) hold the per-trial records that
back every number in the article. Sample files show the schema; run raw data
through `data/sanitize.py` before committing to strip keys, host, and endpoint
details. See `data/README.md` for the schema and regeneration steps.

Track B results are from one week, one client region, one target/control pair.
Track A is a single H100 80GB running `vllm/vllm-openai:v0.26.0`.

## License

MIT — see `LICENSE`. Fill in your name or org in the copyright line before
pushing.

## Article

These scripts accompany *Cold Start Latency on Serverless Inference: What's
Actually Happening in Those Few Seconds*. <!-- add the published article URL here -->

