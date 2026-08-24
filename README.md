# Cold Start Latency on Serverless Inference: A Measured Five-Phase Decomposition

**A reproducible measurement of what an LLM cold start actually costs, decomposed phase by phase on self-hosted hardware and observed end-to-end on a pooled serverless platform.**

- **Track A run (self-hosted):** vLLM `v0.26.0` on a single H100 80GB GPU Droplet, driver 580.173.02 / CUDA 13.0, Ubuntu 22.04.5
- **Track B run (serverless):** 7 days of 5-minute-interval probes against DigitalOcean Serverless Inference, one client region
- **Models:** Qwen3 0.6B / 1.7B / 4B / 8B (Track A); `alibaba-qwen3-32b` target vs `llama3.3-70b-instruct` control (Track B)
- **Volume:** 200 instrumented cold starts across 5 cache conditions, 10 trials per cell (Track A); 1,829 legitimate probes, 1,827 usable (Track B)
- **Everything in this repository is what actually ran:** the harnesses, the cache-clearing logic, the raw per-trial JSON, the analysis code, and the charts it produced.

This repository is the evidence base for a companion article, *"Cold Start Latency on Serverless Inference: What Actually Happens in Those Few Seconds"* (DigitalOcean Community, forthcoming).

---

## Abstract

Cold-start guides fixate on model loading and container spin-up. This study measures the whole thing and finds the folklore points at the wrong phase.

A cold start decomposes into five sequential phases: control-plane scheduling, container and runtime start, weight transfer into VRAM, serving-engine initialization, and first-request prefill. The protocol held the engine, models, and hardware fixed, then peeled back one cache at a time (conditions C0 through C4) so each phase's cost could be attributed rather than guessed. A separate observational track measured the same cold start as a user of a pooled serverless platform experiences it, from outside.

The headline result is that **the phase everyone optimizes is not the one that dominates**. A fully cold 8B start took a median of **157 seconds**; with every cache warm it still took **53 seconds**, of which only ~8 scaled with model size. The rest is CUDA context creation, graph capture, and process startup, which no weight-loading trick can touch. The single biggest avoidable cost was the OS page cache: weight loading ran ~1.5 s/GiB cold and ~0.15 s/GiB warm, worth ~18 seconds at 8B.

The pooled serverless platform hid almost all of it, serving 99% of first requests under **3.9 seconds**. But cold starts could not be forced there, only observed, and the real tail risk turned out to be a platform incident: on one day of seven, a popular model returned first tokens in 80–286 seconds while another stayed fast.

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

At the floor, only weight load (~8 s) scales with model size. Runtime + CUDA init (13.4 s), graph capture (11.5 s), and post-capture startup (7.0 s) are fixed.

![Phase decomposition for Qwen3-8B across cache conditions C0-C4](https://doimages.nyc3.cdn.digitaloceanspaces.com/007BlogBanners2024/2026/MKTG-3052/phases_8b.png)

*Phase decomposition for Qwen3-8B. The C0 total is dominated by the 63s image pull; C4 bottoms out at 53s, mostly fixed engine-init cost.*

![The same decomposition across all four model sizes](https://doimages.nyc3.cdn.digitaloceanspaces.com/007BlogBanners2024/2026/MKTG-3052/phases_grid.png)

*The same decomposition across all four sizes. The C4 floor rises only 49->53s across a 13x parameter range.*

### 2. The page cache is the biggest lever, and it scales

Weight-load time against model size: **~1.48 s/GiB** with a cold page cache, **~0.15 s/GiB** warm. For the 8B model that is an 18-second swing, larger than the compile-cache delta and the biggest single avoidable cost measured.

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

Target-model TTFT over 1,827 usable probes: p50 0.93 s, p90 1.73 s, p99 3.89 s, max 9.30 s. Genuine cold-start candidates were 0.60% of samples, median 3.9 s.

![Target-model TTFT tail distribution on log scale](https://doimages.nyc3.cdn.digitaloceanspaces.com/007BlogBanners2024/2026/MKTG-3052/fig_ttft_tail.png)

*Target-model TTFT tail (log scale). 99% of probes finish under 3.9s; the slowest was 9.3s.*

### 6. The real risk is the incident tail, not the cold start

The control model (`llama3.3-70b-instruct`) had a p99 of 41 s and a worst sample of 286.7 s, almost entirely on 15 August (7.8% of that day's samples over 10 s, fully captured). The target model stayed fast throughout, confirming a model-specific platform incident rather than a network artifact.

![Control versus target TTFT by hour on 15 August](https://doimages.nyc3.cdn.digitaloceanspaces.com/007BlogBanners2024/2026/MKTG-3052/fig_incident.png)

*15 August, control vs target TTFT by hour. The control model spikes to 287s while the target stays flat: a model-specific incident, not platform-wide.*

---

## Methodology

**Fixed variables**

- One H100 80GB GPU Droplet running the Track A harness; one small always-on Droplet running the Track B probe
- `vllm/vllm-openai:v0.26.0`, pinned by digest `sha256:ffb2d59b1c05…`
- `max_model_len` fixed at 4096 across all trials
- 10 measured trials per Track A cell; 5-minute probe interval for 7 days on Track B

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

**Infrastructure (destroyed after data was copied off)**

| Resource | Spec | Region |
| --- | --- | --- |
| GPU Droplet (Track A) | H100 80GB, Ubuntu 22.04.5 | scale-to-zero region |
| Probe Droplet (Track B) | `s-1vcpu` basic | one fixed region |
| Serverless endpoint (Track B) | DigitalOcean Serverless Inference | pooled |

**Known limitations, stated plainly**

- Track A cannot observe Phase 1 (multi-tenant scheduling); there is no scheduler on a Droplet you own.
- Track B is one week, one client region, one target/control pair. The numbers describe that run, not a universal characterization.
- The 8B "cold" weight-load slope is the C2 median (~1.48 s/GiB); other cold-condition derivations land near 1.42.
- 178 setup-error 404s from early runs are excluded as invalid probes, not counted as failures.
- No 70B phase decomposition and no quantization sweep were run; where the article discusses 70B behavior it is explicitly extrapolated.
- If prose and JSON disagree, trust `data/*.jsonl`.

---

## Repository layout

```
track-a/
  coldstart.py           One self-hosted trial: clears caches, times each phase, writes JSON.
  clear_caches.sh        Implements the five cache conditions C0–C4.
  sweep.sh               Runs the randomized model × condition × repeat matrix.
  parse_phases.py        Maps vLLM log lines to phase markers (run --verify first).
  analyze.py             Aggregates trials into the phase table.
track-b/
  tracka_v3.py           One serverless probe cycle: connection timing + control + target + repeat.
analysis/
  analyze_v3.py          Tail distribution and four-discriminator spike classification.
  plot_phases.py         Stacked-bar phase figures from Track A results.
  regress.py             Weight-load-vs-size regression, per condition.
  trim_4b.py             Utility to rebalance an over-sampled cell.
data/
  final.jsonl            200 Track A trials, untouched per-trial output.
  run.jsonl              2,007 Track B probes (1,827 usable).
  sanitize.py            Strips keys, host, and endpoint details before publishing.
  *_sample.jsonl         Schema samples.
figures/
  phases_8b.png, phases_grid.png, fig_weight_slope.png,
  fig_ttft_tail.png, fig_incident.png, fig_compile.png
```

## Reproducing

Against the archived data (no account needed):

```
python3 -m venv .venv && source .venv/bin/activate
pip install matplotlib
python3 analysis/plot_phases.py data/final.jsonl --all-models --out figures/phases_grid.png
python3 analysis/analyze_v3.py data/run.jsonl
```

Against live infrastructure (your own numbers, which are the ones that matter):

```
# Track A — self-hosted decomposition, on a GPU Droplet:
#   https://docs.digitalocean.com/products/droplets/how-to/gpu/
cd track-a
python3 parse_phases.py --verify /tmp/one-real-log.log   # confirm markers match your vLLM version
REPS=10 IMAGE=vllm/vllm-openai:v0.26.0 ./sweep.sh

# Track B — serverless observation, from a small always-on box:
export INFERENCE_API_KEY=...
# add to cron, every 5 minutes:
python3 track-b/tracka_v3.py --base-url https://inference.do-ai.run \
  --target-model alibaba-qwen3-32b --control-model llama3.3-70b-instruct --out run.jsonl
```

Run Track B for at least a week to get a credible tail. This study covered one week from one region; a second region and a longer window are the parts of the protocol it did not execute. If your results differ from anything reported here, that difference is the finding.

---

## Citation

If you use this data or method, please cite:

```
Cold Start Latency on Serverless Inference: What Actually Happens in Those Few Seconds (2026).
https://github.com/mkurup27/cold-start-latency-on-serverless-inference
```

## License

MIT. See [LICENSE](LICENSE).
