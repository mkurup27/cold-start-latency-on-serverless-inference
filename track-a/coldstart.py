#!/usr/bin/env python3
"""
coldstart.py — run ONE instrumented vLLM cold start and emit one JSON record.

Everything is timed from a single clock (this process, on the Droplet host), so
docker-pull time, container-start time, in-container log markers and first-token
latency are all directly comparable. Do not compare across hosts.

Usage (as root, because cache clearing needs it):

  ./coldstart.py --model Qwen/Qwen3-4B --condition C0 --trial 3 >> results.jsonl

Conditions are defined in clear_caches.sh; this script only reports which one it
was told it was running under. Run clear_caches.sh FIRST.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parse_phases import parse as parse_log, to_output  # noqa: E402


def now():
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.isoformat().replace("+00:00", "Z")


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True,
                          text=True, **kw)


def gpu_state():
    q = ("nvidia-smi --query-gpu=name,driver_version,persistence_mode,"
         "clocks.sm,temperature.gpu,memory.used --format=csv,noheader")
    r = sh(q)
    return r.stdout.strip() if r.returncode == 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", default="vllm/vllm-openai:v0.26.0",
                    help="PIN AN EXPLICIT TAG. Never 'latest' — it moves under you.")
    ap.add_argument("--condition", required=True, help="C0..C4, label only")
    ap.add_argument("--trial", type=int, required=True)
    ap.add_argument("--max-model-len", type=int, default=4096,
                    help="Pin this identically across ALL trials. Default context "
                         "for Qwen3 is very large and inflates KV alloc + capture.")
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--enforce-eager", action="store_true",
                    help="Ablation: skips torch.compile AND CUDA graph capture.")
    ap.add_argument("--mount-compile-cache", action="store_true",
                    help="Mount a named volume at VLLM_CACHE_ROOT so compile "
                         "artifacts survive between containers.")
    ap.add_argument("--hf-cache", default="/root/.cache/huggingface")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--prompt-tokens", type=int, default=128,
                    help="Approx prompt length for the first-prefill measurement.")
    args = ap.parse_args()

    rec = {
        "schema": "trackb.coldstart.v1",
        "condition": args.condition,
        "trial": args.trial,
        "model": args.model,
        "image": args.image,
        "max_model_len": args.max_model_len,
        "enforce_eager": args.enforce_eager,
        "mount_compile_cache": args.mount_compile_cache,
        "gpu_before": gpu_state(),
        "host": os.uname().nodename,
        "t": {},
        "sizes": {},
        "ok": False,
    }

    name = f"trackb-{args.condition}-{args.trial}-{int(time.time())}"

    # ---------------- Phase 2: image pull ----------------
    t_pull_start = now()
    rec["t"]["pull_start"] = iso(t_pull_start)
    pull = sh(["docker", "pull", args.image])
    t_pull_end = now()
    rec["t"]["pull_end"] = iso(t_pull_end)
    rec["pull_rc"] = pull.returncode
    if pull.returncode != 0:
        rec["error"] = pull.stderr[-2000:]
        print(json.dumps(rec)); return 1

    insp = sh(["docker", "image", "inspect", "--format",
               "{{.Size}}|{{len .RootFS.Layers}}", args.image])
    if insp.returncode == 0 and "|" in insp.stdout:
        size, layers = insp.stdout.strip().split("|")
        rec["sizes"]["image_bytes"] = int(size)
        rec["sizes"]["image_layers"] = int(layers)

    # weights already on disk? (distinguishes "load" from "download")
    mdir = os.path.join(args.hf_cache, "hub",
                        "models--" + args.model.replace("/", "--"))
    if os.path.isdir(mdir):
        du = sh(["du", "-sb", mdir])
        if du.returncode == 0:
            rec["sizes"]["weights_bytes_on_disk"] = int(du.stdout.split()[0])
        rec["weights_prestaged"] = True
    else:
        rec["weights_prestaged"] = False

    # ---------------- Phase 3: container start ----------------
    cmd = ["docker", "run", "-d", "--name", name, "--gpus", "all",
           "--ipc=host", "-p", f"{args.port}:8000",
           "-v", f"{args.hf_cache}:/root/.cache/huggingface"]
    if args.mount_compile_cache:
        cmd += ["-v", "trackb-vllm-cache:/root/.cache/vllm"]
    cmd += ["-e", "HF_HUB_OFFLINE=1"] if rec["weights_prestaged"] else []
    cmd += [args.image,
            "--model", args.model,
            "--max-model-len", str(args.max_model_len),
            "--gpu-memory-utilization", str(args.gpu_mem_util),
            "--host", "0.0.0.0", "--port", "8000"]
    if args.enforce_eager:
        cmd += ["--enforce-eager"]

    rec["docker_cmd"] = " ".join(shlex.quote(c) for c in cmd)

    t_run_start = now()
    rec["t"]["run_start"] = iso(t_run_start)
    run = sh(cmd)
    if run.returncode != 0:
        rec["error"] = run.stderr[-2000:]
        print(json.dumps(rec)); return 1
    cid = run.stdout.strip()
    rec["container_id"] = cid[:12]
    rec["t"]["run_returned"] = iso(now())

    st = sh(["docker", "inspect", "--format",
             "{{.Created}}|{{.State.StartedAt}}", cid])
    if st.returncode == 0 and "|" in st.stdout:
        created, started = st.stdout.strip().split("|")
        rec["t"]["container_created"] = created
        rec["t"]["container_started"] = started

    # Stream logs to disk in the background so we never block the poller.
    logpath = f"/tmp/{name}.log"
    logfh = open(logpath, "w")
    tailer = subprocess.Popen(["docker", "logs", "-f", "-t", cid],
                              stdout=logfh, stderr=subprocess.STDOUT)

    # ---------------- Phases 5-6: ready, then first prefill ----------------
    # Two independent measurements, because they answer different questions:
    #   t_health   — when the server says it is ready (what an orchestrator sees)
    #   t_served   — when a request that arrived at t=0 would actually get a token
    #                (what a real serverless user experiences)
    # The gap between them is the part nobody instruments.
    base = f"http://127.0.0.1:{args.port}"
    result = {"health": None, "served": None, "ttft": None, "attempts": 0}
    stop = threading.Event()

    def poll_health():
        while not stop.is_set():
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    if r.status == 200:
                        result["health"] = now()
                        return
            except Exception:
                pass
            time.sleep(0.05)

    hthread = threading.Thread(target=poll_health, daemon=True)
    hthread.start()

    prompt = "The quick brown fox jumps over the lazy dog. " * max(1, args.prompt_tokens // 10)
    body = json.dumps({
        "model": args.model,
        "prompt": prompt,
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": True,
    }).encode()

    deadline = time.time() + args.timeout
    while time.time() < deadline:
        result["attempts"] += 1
        req = urllib.request.Request(base + "/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        t_sent = now()
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                for line in resp:
                    if line.startswith(b"data:") and b"[DONE]" not in line:
                        t_tok = now()
                        result["served"] = t_tok
                        result["ttft"] = (t_tok - t_sent).total_seconds()
                        break
            if result["served"]:
                break
        except Exception:
            pass
        time.sleep(0.25)

    stop.set()

    if result["health"]:
        rec["t"]["health_ok"] = iso(result["health"])
    if result["served"]:
        rec["t"]["first_token"] = iso(result["served"])
        rec["ttft_of_final_attempt_s"] = round(result["ttft"], 4)
        rec["ok"] = True
    rec["request_attempts"] = result["attempts"]
    rec["gpu_after"] = gpu_state()

    # ---------------- collect + tear down ----------------
    time.sleep(1.0)
    tailer.terminate()
    logfh.close()
    with open(logpath) as fh:
        events, reported = parse_log(fh.readlines())
    rec["vllm"] = to_output(events, reported, t_zero=rec["t"]["pull_start"])
    rec["logfile"] = logpath

    # Headline spans, all from the one clock.
    def d(a, b):
        try:
            ta = datetime.fromisoformat(rec["t"][a].replace("Z", "+00:00"))
            tb = datetime.fromisoformat(rec["t"][b].replace("Z", "+00:00"))
            return round((tb - ta).total_seconds(), 4)
        except (KeyError, ValueError, AttributeError):
            return None

    rec["spans_s"] = {
        "p2_image_pull":        d("pull_start", "pull_end"),
        "p3a_container_start":  d("run_start", "container_started"),
        "p3b_runtime_init":     None,   # filled below
        "p4_to_p5_engine":      None,
        "p6_ready_to_served":   d("health_ok", "first_token"),
        "total_pull_to_served": d("pull_start", "first_token"),
        "total_run_to_served":  d("run_start", "first_token"),
    }
    fo = rec["vllm"]["markers"].get("process_first_output", {}).get("abs")
    if fo and "container_started" in rec["t"]:
        rec["t"]["process_first_output"] = fo
        rec["spans_s"]["p3b_runtime_init"] = d("container_started", "process_first_output")
    hl = rec["vllm"]["markers"].get("http_listening", {}).get("abs")
    if fo and hl:
        rec["t"]["http_listening"] = hl
        rec["spans_s"]["p4_to_p5_engine"] = d("process_first_output", "http_listening")

    sh(["docker", "rm", "-f", cid])
    print(json.dumps(rec))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
