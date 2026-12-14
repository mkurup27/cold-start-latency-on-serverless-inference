#!/usr/bin/env python3
"""
tracka_v3.py -- observational cold-start sampling for POOLED serverless inference.

Naming: this harness was "Track A" during development; the article and README
call the serverless track "Track B". The file name and the record schema
("tracka.observational.v3") keep the old letter so existing data stays valid.

WHY THIS REPLACES THE FORCING DESIGN
------------------------------------
v1 of this harness tried to force a cold start by idling an endpoint, then measuring the
next request. That design is invalid for DigitalOcean Serverless Inference:
capacity is pooled across all customers, so there is no per-customer instance to
idle. Your silence does not make the model cold -- other tenants' traffic keeps
it warm. wait_for_scale_to_zero() was not merely unimplemented in v1; it is
un-implementable for this product.

Cold starts still HAPPEN on a pooled platform -- capacity scales with aggregate
demand and models get evicted -- but you cannot CAUSE one. So this harness stops
trying to induce the event and instead samples for it: probe continuously, and
characterise the tail of the TTFT distribution.

THE HARD PART IS ATTRIBUTION
----------------------------
From outside the pool, a TTFT spike could be: a model load, queueing behind
other tenants, network path variance, client-side connection setup, routing to a
different node, or throttling. This harness records four discriminators so those
can be told apart in analysis rather than assumed:

  1. DNS / TCP / TLS timed separately         -> rules out client-side setup
  2. A CONTROL model probed in the same sample -> a spike on the target but not
     the control is model-specific, not network- or platform-wide
  3. TTFT and inter-token latency (ITL) split -> a model load delays the FIRST
     token; congestion degrades ALL tokens
  4. An immediate repeat of the same request   -> warm baseline under identical
     network conditions, seconds apart

None of these prove a model load occurred. They constrain the alternatives.
Report findings as "consistent with", not "caused by".

USAGE
  export INFERENCE_API_KEY="..."
  python3 tracka_v3.py \
      --base-url https://inference.do-ai.run \
      --target-model <obscure-catalog-model> \
      --control-model <popular-flagship-model> \
      --out samples.jsonl

Intended to run from cron every 5 minutes for >= 7 days. Before starting, and
hourly during the run, add --check-models to confirm both IDs are still served;
a model retired mid-run shows up as HTTP 404s, not as latency.
"""

import argparse
import json
import os
import socket
import ssl
import statistics as st
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

SCHEMA = "tracka.observational.v3"

# Response headers worth keeping: a changing request/instance id across samples
# is evidence of routing to a different node. Header names vary by provider --
# run --dump-headers once and add whatever this platform actually returns.
HEADERS_OF_INTEREST = [
    "x-request-id", "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens", "cf-ray", "server", "x-served-by",
    "x-instance-id", "x-do-region",
    # Exposed by DO Serverless Inference as of Dec 2026 (no cf-ray any more).
    "x-ratelimit-remaining-tokens-per-minute",
    "x-model-router-selected-route", "x-model-affinity", "x-inference-routing",
]


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def timed_connect(url, timeout=30):
    """DNS / TCP / TLS, each on its own, so connection cost can never be
    mistaken for server-side latency (this is what produced v1's two >5s
    'cold starts', both of which were first-in-batch requests)."""
    parts = urllib.parse.urlparse(url)
    host = parts.hostname
    port = parts.port or (443 if parts.scheme == "https" else 80)
    out = {"dns_s": None, "tcp_s": None, "tls_s": None, "error": None}

    t0 = time.perf_counter()
    try:
        info = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        out["error"] = repr(exc)
        return out
    t1 = time.perf_counter()
    out["dns_s"] = round(t1 - t0, 4)
    out["resolved_ip"] = info[0][4][0] if info else None

    family, socktype, proto, _, sockaddr = info[0]
    sock = socket.socket(family, socktype, proto)
    sock.settimeout(timeout)
    try:
        sock.connect(sockaddr)
        t2 = time.perf_counter()
        out["tcp_s"] = round(t2 - t1, 4)
        if parts.scheme == "https":
            ctx = ssl.create_default_context()
            with ctx.wrap_socket(sock, server_hostname=host):
                pass
            out["tls_s"] = round(time.perf_counter() - t2, 4)
        else:
            out["tls_s"] = 0.0
            sock.close()
    except OSError as exc:
        out["error"] = repr(exc)
        try:
            sock.close()
        except OSError:
            pass
    return out


def probe(base_url, model, api_key, prompt, max_tokens, timeout):
    """One streamed completion. Splits TTFT from inter-token latency.

    A model-load event should inflate ttft_s while leaving itl_median_s alone.
    Congestion or throttling should degrade both. Recording only TTFT (as v1
    did) cannot distinguish these.
    """
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode()

    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    rec = {"model": model, "ttft_s": None, "ttfb_s": None, "total_s": None,
           "itl_median_s": None, "itl_max_s": None, "n_tokens": 0,
           "reasoning_tokens": 0, "content_tokens": 0,
           "sse_lines": 0, "empty_delta_chunks": 0, "finish_reason": None,
           "status": None, "error": None, "headers": {}}

    t0 = time.perf_counter()
    token_times = []
    n_reasoning = 0
    n_content = 0
    n_lines = 0
    n_empty = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            # TTFB: response headers are available. Behind a CDN/proxy this is
            # when the EDGE accepted the request -- it can be fast while the
            # backend is still loading a model. A large ttft_s with a small
            # ttfb_s is the signature of "proxy said 200, origin had nothing
            # to send yet", which is what a pool scale-up looks like from
            # outside. Recording only one of the two cannot distinguish a
            # cold backend from a slow network.
            rec["ttfb_s"] = round(time.perf_counter() - t0, 4)
            rec["status"] = resp.status
            rec["headers"] = {h: resp.headers.get(h)
                              for h in HEADERS_OF_INTEREST
                              if resp.headers.get(h) is not None}
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                n_lines += 1
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or [{}]
                if choices[0].get("finish_reason"):
                    rec["finish_reason"] = choices[0]["finish_reason"]
                delta = choices[0].get("delta", {}) or {}
                # TTFT is time to the FIRST GENERATED TOKEN, whatever kind it
                # is. Reasoning models (Qwen3-32B, GLM, MiMo) emit thinking in
                # `reasoning_content`; counting only `content` would skip the
                # entire thinking phase -- and with a small max_tokens the model
                # may never reach content at all, yielding ttft_s=None on every
                # sample. The leading `content: ""` chunk is empty and falsy,
                # so it is counted as an empty delta rather than a token.
                # Providers disagree on the thinking field name: some stream
                # `reasoning_content`, others `reasoning`. Missing one would
                # count every thinking token as an empty delta.
                if delta.get("content"):
                    n_content += 1
                    token_times.append(time.perf_counter())
                elif delta.get("reasoning_content") or delta.get("reasoning"):
                    n_reasoning += 1
                    token_times.append(time.perf_counter())
                else:
                    n_empty += 1
        rec["total_s"] = round(time.perf_counter() - t0, 4)
        rec["sse_lines"] = n_lines
        rec["empty_delta_chunks"] = n_empty
        # A 200 that produced no tokens is NOT a success. Distinguish "the
        # stream never carried anything" (sse_lines low) from "the stream
        # carried only empty deltas" (sse_lines high, n_tokens 0) -- the first
        # points at the origin, the second at generation stalling.
        if not token_times and rec["error"] is None:
            rec["error"] = (f"200 but no tokens: sse_lines={n_lines}, "
                            f"empty_deltas={n_empty}, "
                            f"finish_reason={rec['finish_reason']}")
    except urllib.error.HTTPError as exc:
        rec["status"] = exc.code
        rec["error"] = f"HTTP {exc.code}: {exc.reason}"
        rec["total_s"] = round(time.perf_counter() - t0, 4)
        if rec["ttfb_s"] is None:
            rec["ttfb_s"] = rec["total_s"]
        return rec
    except Exception as exc:  # noqa: BLE001
        rec["error"] = repr(exc)
        rec["total_s"] = round(time.perf_counter() - t0, 4)
        return rec

    if token_times:
        rec["ttft_s"] = round(token_times[0] - t0, 4)
        rec["n_tokens"] = len(token_times)
        rec["reasoning_tokens"] = n_reasoning
        rec["content_tokens"] = n_content
        gaps = [b - a for a, b in zip(token_times, token_times[1:])]
        if gaps:
            rec["itl_median_s"] = round(st.median(gaps), 5)
            rec["itl_max_s"] = round(max(gaps), 5)
    return rec


def list_models(base_url, api_key, timeout=30):
    url = base_url.rstrip("/") + "/v1/models"
    req = urllib.request.Request(url)
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
    return {m.get("id") for m in body.get("data", [])}


def droplet_region(timeout=1.0):
    """Region slug from the DigitalOcean metadata service, or None off-Droplet."""
    url = "http://169.254.169.254/metadata/v1/region"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode().strip() or None
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--target-model", required=True,
                    help="The model under study. Prefer a LOW-TRAFFIC catalog "
                         "model -- a flagship is kept warm by other tenants and "
                         "will rarely show a scale-up event.")
    ap.add_argument("--control-model", default=None,
                    help="A HIGH-TRAFFIC model probed in the same sample. If "
                         "the target spikes and the control does not, the cause "
                         "is model-specific rather than network-wide. Strongly "
                         "recommended -- without it, spikes are uninterpretable.")
    ap.add_argument("--prompt", default="Reply with the single word: ok")
    ap.add_argument("--max-tokens", type=int, default=16,
                    help="Needs to be >1 so inter-token latency is measurable. "
                         "16 is enough for a median and cheap in tokens.")
    ap.add_argument("--timeout", type=float, default=300,
                    help="Socket timeout per read, not a total deadline: a "
                         "stream that keeps sending bytes can run longer. In "
                         "the v3 run, stalled streams closed at ~600s with "
                         "no tokens.")
    ap.add_argument("--repeat-delay-s", type=float, default=2.0)
    ap.add_argument("--no-repeat", action="store_true",
                    help="Skip the immediate second probe (halves token spend, "
                         "loses the within-sample warm baseline)")
    ap.add_argument("--dump-headers", action="store_true",
                    help="Print all response headers from /v1/models and from "
                         "one streamed chat completion to the target, then "
                         "exit. Run once, then extend HEADERS_OF_INTEREST.")
    ap.add_argument("--check-models", action="store_true",
                    help="Confirm the target and control IDs are listed by "
                         "/v1/models, then exit (non-zero if either is "
                         "missing). Run before starting cron, and hourly "
                         "during the run to catch a retirement early.")
    ap.add_argument("--client-region", default=None,
                    help="Written into every record. Defaults to the Droplet "
                         "metadata region, or CLIENT_REGION if set.")
    ap.add_argument("--out", default="samples.jsonl")
    args = ap.parse_args()

    api_key = os.environ.get("INFERENCE_API_KEY")
    if not api_key:
        print("warning: INFERENCE_API_KEY not set", file=sys.stderr)

    if args.check_models:
        try:
            ids = list_models(args.base_url, api_key)
        except Exception as exc:  # noqa: BLE001
            print(f"{now_iso()}  check-models error: {exc!r}")
            sys.exit(2)
        wanted = [m for m in (args.target_model, args.control_model) if m]
        missing = [m for m in wanted if m not in ids]
        status = "MISSING " + ",".join(missing) if missing else "ok"
        print(f"{now_iso()}  check-models {status}  "
              f"({len(ids)} models listed)")
        sys.exit(1 if missing else 0)

    if args.dump_headers:
        url = args.base_url.rstrip("/") + "/v1/models"
        req = urllib.request.Request(url)
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        print("=== GET /v1/models")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                for k, v in resp.headers.items():
                    print(f"{k}: {v}")
        except Exception as exc:  # noqa: BLE001
            print(f"error: {exc!r}", file=sys.stderr)
        print(f"\n=== POST /v1/chat/completions ({args.target_model})")
        url = args.base_url.rstrip("/") + "/v1/chat/completions"
        body = json.dumps({
            "model": args.target_model,
            "messages": [{"role": "user", "content": args.prompt}],
            "max_tokens": args.max_tokens, "temperature": 0.0,
            "stream": True,
        }).encode()
        req = urllib.request.Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                for k, v in resp.headers.items():
                    print(f"{k}: {v}")
                print("\n--- first SSE lines")
                for i, raw in enumerate(resp):
                    line = raw.decode("utf-8", "replace").strip()
                    if line:
                        print(line)
                    if i >= 12:
                        break
        except urllib.error.HTTPError as exc:
            print(f"HTTP {exc.code}: {exc.read().decode()[:500]}",
                  file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"error: {exc!r}", file=sys.stderr)
        return

    region = (args.client_region or os.environ.get("CLIENT_REGION")
              or droplet_region())

    rec = {
        "schema": SCHEMA,
        "harness_version": "3.1",
        "timestamp": now_iso(),
        "client_region": region,
        "base_url": args.base_url,
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
    }

    # 1. Connection cost, isolated.
    rec["connect"] = timed_connect(args.base_url)

    # 2. Control model FIRST. It also warms the HTTP path, so the target probe
    #    is not paying connection setup. Ordering matters: control-then-target
    #    means any residual setup cost lands on the control, not the target.
    if args.control_model:
        rec["control"] = probe(args.base_url, args.control_model, api_key,
                               args.prompt, args.max_tokens, args.timeout)

    # 3. The measurement.
    rec["target"] = probe(args.base_url, args.target_model, api_key,
                          args.prompt, args.max_tokens, args.timeout)

    # 4. Immediate repeat -> warm baseline under the same network conditions.
    if not args.no_repeat:
        time.sleep(args.repeat_delay_s)
        rec["target_repeat"] = probe(args.base_url, args.target_model, api_key,
                                     args.prompt, args.max_tokens, args.timeout)
        t, r = rec["target"].get("ttft_s"), rec["target_repeat"].get("ttft_s")
        rec["ttft_delta_s"] = round(t - r, 4) if (t and r) else None
    else:
        rec["ttft_delta_s"] = None

    rec["ok"] = rec["target"].get("ttft_s") is not None

    with open(args.out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()

    t = rec["target"]
    print(f"{rec['timestamp']}  target_ttft={t.get('ttft_s')}  "
          f"ttfb={t.get('ttfb_s')}  itl_med={t.get('itl_median_s')}  "
          f"control_ttft={(rec.get('control') or {}).get('ttft_s')}  "
          f"delta={rec['ttft_delta_s']}  ok={rec['ok']}")


if __name__ == "__main__":
    main()
