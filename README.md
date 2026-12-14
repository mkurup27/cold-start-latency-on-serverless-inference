# Cold Start Latency on Serverless Inference: A Measured Five-Phase Decomposition

**A reproducible measurement of what an LLM cold start actually costs, decomposed phase by phase on self-hosted hardware and observed end-to-end on a pooled serverless platform.**

- **Track A run (self-hosted):** vLLM `v0.26.0` on a single H100 80GB GPU Droplet, driver 580.173.02 / CUDA 13.0, Ubuntu 22.04.5
- **Track B runs (serverless):** two separate weeks of 5-minute-interval probes against DigitalOcean Serverless Inference from a Droplet in BLR1: 12–18 August 2026 and 3–10 December 2026
- **Models:** Qwen3 0.6B / 1.7B / 4B / 8B (Track A); `alibaba-qwen3-32b` target vs `llama3.3-70b-instruct` control (Track B, August); `mistral-3-14B` target vs `deepseek-v4.1-flash` control (Track B, December)
- **Volume:** 200 instrumented cold starts across 5 cache conditions, 10 trials per cell (Track A); 1,829 legitimate probes, 1,827 usable (August); 2,016 probes, 2,016 usable (December)
- **Everything in this repository is what actually ran:** the harnesses, the cache-clearing logic, the raw per-trial JSON, the analysis code, and the charts it produced.

This repository is the evidence base for the DigitalOcean Community article [Cold Start Latency on Serverless Inference](https://www.digitalocean.com/community/conceptual-articles/cold-start-latency-on-serverless-inference) (published 26 August 2026; refreshed December 2026 with the second Track B run).

---

## Abstract

Cold-start guides fixate on model loading and container spin-up. This study measures the whole thing and finds the folklore points at the wrong phase.

A cold start decomposes into five sequential phases: control-plane scheduling, container and runtime start, weight transfer into VRAM, serving-engine initialization, and first-request prefill. The protocol held the engine, models, and hardware fixed, then peeled back one cache at a time (conditions C0 through C4) so each phase's cost could be attributed rather than guessed. A separate observational track measured the same cold start as a user of a pooled serverless platform experiences it, from outside.

The headline result is that **the phase everyone optimizes is not the one that dominates**. A fully cold 8B start took a median of **157 seconds**; with every cache warm it still took **53 seconds**, of which only ~8 scaled with model size. The rest is CUDA context creation, graph capture, and process startup, which no weight-loading trick can touch. The single biggest avoidable cost was the OS page cache: weight loading ran ~1.48 s/GiB cold and ~0.15 s/GiB warm, worth ~18 seconds at 8B.

The pooled serverless platform hid almost all of it. Across two probe weeks with different models, 99% of target-model requests returned a first token in under **4 seconds** (p99 3.89 s in August, 2.53 s in December), and cold starts could only be observed, not forced. The one serious tail event was an incident, not a cold start: in August, on a popular model three days from retirement, first tokens took up to 287 seconds and 15% of that day's requests never got one. December's week had nothing comparable.

The conclusion is architectural: **caching is necessary but not sufficient**, and the choice between self-hosting and pooled serverless is a choice between a bounded, predictable worst case and an excellent median with a rare tail you do not control.

---

## Key findings

### 1. The self-hosted floor is fixed cost, not weight loading

| Condition (8B) | What's warm | Total to first token |
| --- | --- | --- |
| C0 | Nothing | **156.8 s** |
| C1 | Container image | 98.9 s |
| C2 | + weights on disk | 101.5 s |
| C3 | + compile cache | 78.2 s |
| C4 | + page cache (floor) | **52.9 s** |

At the floor, weight load is only ~8 s and grows most with model size (5.8 s at 0.6B). Process start + imports (13.4 s, the `p3b_runtime_init` span), vLLM startup (7.1 s), graph capture (11.5 s), and post-capture startup (7.0 s) are near-fixed.

![Phase decomposition for Qwen3-8B across cache conditions C0-C4](https://doimages.nyc3.cdn.digitaloceanspaces.com/007BlogBanners2024/2026/MKTG-3052/phases_8b.png)

*Phase decomposition for Qwen3-8B. The C0 total is dominated by the 63s image pull; C4 bottoms out at 53s, mostly fixed engine-init cost.*

![The same decomposition across all four model sizes](https://doimages.nyc3.cdn.digitaloceanspaces.com/007BlogBanners2024/2026/MKTG-3052/phases_grid.png)

*The same decomposition across all four sizes. The C4 floor rises only 49->53s across a 13x parameter range.*

### 2. The page cache is the biggest lever, and it scales

Weight-load time against model size: **~1.48 s/GiB** with a cold page cache (`analysis/regress.py`, C0–C2 fit, R² 0.994), **~0.15 s/GiB** warm. For the 8B model that is an 18-second swing, larger than the compile-cache delta and the biggest single avoidable cost measured.

![Weight-load time versus model size, cold versus warm page cache](https://doimages.nyc3.cdn.digitaloceanspaces.com/007BlogBanners2024/2026/MKTG-3052/fig_weight_slope.png)

*Weight-load time vs model size. Cold page cache scales at ~1.48 s/GiB; warm collapses to ~0.15 s/GiB.*

The compile cache is a separate lever, acting on a different phase: it cuts torch.compile time roughly fourfold, while the page cache leaves compile untouched.

![torch.compile time by condition for four model sizes](https://doimages.nyc3.cdn.digitaloceanspaces.com/007BlogBanners2024/2026/MKTG-3052/fig_compile.png)

*torch.compile time by condition. The compile cache cuts it ~4x (C2->C3); warming the page cache (C3->C4) barely moves it. Similar across model sizes.*

### 3. The floor barely moves across a 13× parameter range

The warm-cache floor rose only from 48.6 s (0.6B) to 52.9 s (8B). A smaller model does not rescue the fixed startup cost.

### 4. You cannot force a cold start on pooled serverless

Capacity is shared across all customers, so there is no per-customer instance to idle. A first attempt using the standard forcing methodology produced 41 samples with a 1.05 s median and no relationship to idle duration: a correct measurement of a pool that was always warm. The method had to change from forcing to observation.

### 5. Pooling hides almost the entire cold start

| Target TTFT | December 2026 (`mistral-3-14B`, n=2,016) | August 2026 (`alibaba-qwen3-32b`, n=1,827) |
| --- | --- | --- |
| p50 | 1.52 s | 0.93 s |
| p90 | 1.91 s | 1.73 s |
| p95 | 2.03 s | 2.26 s |
| p99 | 2.53 s | 3.89 s |
| max | 5.25 s | 9.30 s |
| Cold-start candidates | 0 by default; at most 1 (0.05%) | 14 (0.77%), median 3.9 s |

The two runs use different models and a different network path (see Methodology), so compare their shapes, not their medians. The December "at most 1" is a 5.25 s probe on 5 December whose control and immediate repeat were both normal; the default classifier labels it congestion because inter-token latency rose from 2 to 5 ms over only two gaps, which is too little to trust. With `--baseline global` it is the single candidate.

![Target-model TTFT tail distribution, December 2026, log scale](https://doimages.nyc3.cdn.digitaloceanspaces.com/007BlogBanners2024/2026/MKTG-3052/fig_ttft_tail_dec2026.png)

*Target-model TTFT tail, December 2026 (log scale). 99% of probes finished under 2.6s; the slowest was 5.25s. The August version is `figures/fig_ttft_tail.png`.*

### 6. The incident tail: seen once, during a retirement

In August the control model (`llama3.3-70b-instruct`) had a p99 of 41 s and a worst sample of 286.7 s, most of it on 15 August, three days before the model was retired. That day 7.8% of control probes that answered took over 10 s, and another 44 of 288 never returned a first token (42 of them held the stream open for about 600 s). Counting both, about 22% of that day's control probes were slow or failed. The target stayed fast all day (≤3.1 s, no failures), so this was a model-specific incident, not a network artifact.

On the other August days the control peaked at 21–80 s, with 0.7–3.2% of answered probes over 10 s and 0–6 stalls a day. In December the control (`deepseek-v4.1-flash`) had 2 probes over 10 s in the whole week (peak 13.3 s) and no failures.

![Control versus target TTFT by hour on 15 August, with stalled requests marked](https://doimages.nyc3.cdn.digitaloceanspaces.com/007BlogBanners2024/2026/MKTG-3052/fig_incident_aug15_v2.png)

*15 August, control vs target TTFT by hour. The control spikes to 287s and 44 of its requests stall without a first token (✕); the target stays flat. `figures/fig_incident.png` is the originally published version, which omits the stalls.*

---

## Methodology

**Fixed variables**

- One H100 80GB GPU Droplet running the Track A harness; one small always-on Droplet in BLR1 running the Track B probe
- `vllm/vllm-openai:v0.26.0`, pinned by digest `sha256:ffb2d59b1c05…`
- `max_model_len` fixed at 4096 across all trials
- 10 measured trials per Track A cell; 5-minute probe interval for 7 days per Track B run
- Track B prompt "Reply with the single word: ok", `max_tokens=16`, `temperature=0`, in both runs

**Track A — the five cache conditions**

Each condition leaves one more cache warm than the last, so the difference between adjacent conditions isolates one phase.

1. **C0.** Everything cold (image, weights, compile cache, page cache all cleared).
2. **C1.** Container image warm.
3. **C2.** Weights present on disk, page cache dropped.
4. **C3.** Compile cache warm.
5. **C4.** Page cache warm — the irreducible floor.

**Track B — what each probe records**

- **Connection timing:** DNS, TCP, and TLS timed separately, so client-side setup is never mistaken for server-side latency.
- **Control model:** a popular model probed alongside the target, so a spike on the target but not the control is model-specific.
- **Inter-token latency:** split from TTFT, so a model load (delays the first token) is distinguishable from congestion (degrades all tokens).
- **Immediate repeat:** each request re-sent seconds later for a warm baseline under identical network conditions.
- **TTFT** is the first generated token of any kind, including reasoning tokens (`reasoning_content` or `reasoning`). The August target and the December control both stream reasoning first.

**Track B — the two runs**

| | August 2026 | December 2026 |
| --- | --- | --- |
| Window (UTC) | 12 Aug 10:10 → 18 Aug 20:30 (last usable probe) | 3 Dec 09:05 → 10 Dec 09:00 |
| Target / control | `alibaba-qwen3-32b` / `llama3.3-70b-instruct` | `mistral-3-14B` / `deepseek-v4.1-flash` |
| Probe cycles | 2,007 recorded; 178 target 404s excluded; 1,829 legitimate | 2,016 of 2,016 slots |
| Failures | Target 2 (one HTTP 500, one 200 with no tokens); control 52 stalls | None on either model |
| Network path | Cloudflare edge in Bangalore (`cf-ray` …-BLR, some BOM) | Endpoint resolved to an internal DigitalOcean address; no Cloudflare headers |
| Model status | Final week before both models' retirement on 18 Aug | Both models listed in every hourly check |
| Harness | `tracka_v3.py` as first published | `tracka_v3.py` 3.1 (adds `--check-models`, `client_region`, `reasoning` field) |

**Infrastructure (destroyed after data was copied off)**

| Resource | Spec | Region |
| --- | --- | --- |
| GPU Droplet (Track A) | H100 80GB, Ubuntu 22.04.5 | scale-to-zero region |
| Probe Droplet (Track B) | Basic, 1 vCPU (December: 1 GB, Ubuntu 24.04, Python 3.12) | BLR1 |
| Serverless endpoint (Track B) | DigitalOcean Serverless Inference | pooled |

**Known limitations, stated plainly**

- Track A cannot observe Phase 1 (multi-tenant scheduling); there is no scheduler on a Droplet you own.
- Each Track B run is one week, one client region, one target/control pair. The two runs differ in models and network path, so they are not a before/after comparison of the platform.
- The 178 August 404s are the probe models' retirement taking effect on 18–19 August (154 of them also hit the control), not setup errors. They are excluded as probes that measured nothing.
- The August run fell in the models' final week before retirement, including the 15 August incident.
- "Low-traffic" and "popular" are inferred from catalog position and retirement replacements; no traffic figures were available.
- Ministral 3 14B answers the probe prompt in about 3 tokens, so the inter-token-latency check is weak for the December target.
- The article's earlier count of 11 August cold-start candidates (median 3.9 s) does not reproduce; `analyze_v3.py` with default settings gives 14 (0.77%), median 3.89 s, and `--spike-threshold 4` gives 11 with a 4.76 s median.
- The cold-cache column of the per-model weight-load table in the article (6.6 / 9.0 / 15.2 / 26.5 s) has not been re-derived from `final.jsonl`; use `analysis/regress.py` for the slope.
- No 70B phase decomposition and no quantization sweep were run; where the article discusses 70B behavior it is explicitly extrapolated.
- If prose and JSON disagree, trust `data/*.jsonl`.

**Naming note.** During development the tracks had the opposite letters: the serverless harness is `track-b/tracka_v3.py` with schema `tracka.observational.v3`, and the self-hosted harness writes schema `trackb.coldstart.v1` and names its containers `trackb-*`. The file names and schemas were kept so existing data stays valid. Everywhere in prose, Track A is self-hosted and Track B is serverless.

---

## Repository layout

```bash
track-a/
  coldstart.py           One self-hosted trial: clears caches, times each phase, writes JSON.
  clear_caches.sh        Implements the five cache conditions C0–C4.
  sweep.sh               Runs the randomized model × condition × repeat matrix.
  parse_phases.py        Maps vLLM log lines to phase markers (run --verify first).
  analyze.py             Aggregates trials into the phase table.
track-b/
  tracka_v3.py           One serverless probe cycle: connection timing + control + target + repeat.
                         Also --check-models (are both IDs served?) and --dump-headers.
analysis/
  analyze_v3.py          Tail distribution, per-day table, and four-discriminator spike classification.
                         Excludes target 404s and reports when they happened.
  plot_track_b.py        Track B figures: TTFT tail, and control vs target by hour for one day.
  plot_phases.py         Stacked-bar phase figures from Track A results.
  regress.py             Weight-load-vs-size regression, per condition.
  trim_4b.py             Utility to rebalance an over-sampled cell.
data/
  final.jsonl            200 Track A trials, untouched per-trial output.
  run.jsonl              Track B, August 2026: 2,007 cycles (1,829 legitimate, 1,827 usable).
  rerun-2026-12/         Track B, December 2026: run.jsonl (2,016 cycles), logs, daily summaries,
                         analysis.txt.
  sanitize.py            Strips keys, host, and endpoint details before publishing.
  *_sample.jsonl         Schema samples (run_rerun_sample.jsonl is the December schema).
figures/
  phases_8b.png, phases_grid.png, fig_weight_slope.png, fig_compile.png   Track A
  fig_ttft_tail_dec2026.png, fig_incident_aug15_v2.png                    Track B, current article
  fig_ttft_tail.png, fig_incident.png                                     Track B, August, as first published
  rerun-2026-12/         Per-day control vs target plots from the December run.
```

## Reproducing

Against the archived data (no account needed):

```command
python3 -m venv .venv && source .venv/bin/activate
pip install matplotlib
python3 analysis/plot_phases.py data/final.jsonl --all-models --out figures/phases_grid.png
python3 analysis/regress.py data/final.jsonl
python3 analysis/analyze_v3.py data/run.jsonl
python3 analysis/analyze_v3.py data/rerun-2026-12/run.jsonl
python3 analysis/plot_track_b.py data/rerun-2026-12/run.jsonl tail --out figures/fig_ttft_tail_dec2026.png
python3 analysis/plot_track_b.py data/run.jsonl incident --day 2026-08-15 --out figures/fig_incident_aug15_v2.png
```

Against live infrastructure (your own numbers, which are the ones that matter):

```bash
# Track A — self-hosted decomposition, on a GPU Droplet:
#   https://docs.digitalocean.com/products/droplets/how-to/gpu/
cd track-a
python3 parse_phases.py --verify /tmp/one-real-log.log   # confirm markers match your vLLM version
REPS=10 IMAGE=vllm/vllm-openai:v0.26.0 ./sweep.sh

# Track B — serverless observation, from a small always-on box.
# Pick a current low-traffic target and a popular control from
#   https://docs.digitalocean.com/products/inference/details/models/
export INFERENCE_API_KEY=...
B=https://inference.do-ai.run
python3 track-b/tracka_v3.py --base-url $B --target-model mistral-3-14B \
  --control-model deepseek-v4.1-flash --check-models     # both IDs served?
python3 track-b/tracka_v3.py --base-url $B --target-model mistral-3-14B --dump-headers
# then cron, every 5 minutes:
python3 track-b/tracka_v3.py --base-url $B --target-model mistral-3-14B \
  --control-model deepseek-v4.1-flash --out run.jsonl
# and hourly, to catch a retirement early:
python3 track-b/tracka_v3.py --base-url $B --target-model mistral-3-14B \
  --control-model deepseek-v4.1-flash --check-models >> check.log
```

Run Track B for at least a week to get a credible tail. Models in the serverless catalog are retired on a 14-day notice (see the [Model Support Policy](https://docs.digitalocean.com/products/inference/details/model-support-policy/)), so check that neither model is near retirement before you start. This study covered two weeks from one region; a second region and a longer window are the parts of the protocol it did not execute. If your results differ from anything reported here, that difference is the finding.

---

## Citation

If you use this data or method, please cite:

```bash
Cold Start Latency on Serverless Inference: What Causes It, How to Reduce It, and What We Measured (2026).
https://github.com/mkurup27/cold-start-latency-on-serverless-inference
```

## License

MIT. See [LICENSE](LICENSE).
