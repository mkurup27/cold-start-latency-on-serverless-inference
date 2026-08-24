#!/usr/bin/env bash
# sweep.sh — run the full condition x model x repetition matrix in RANDOM order.
#
# Random order matters. Cold starts are network-sensitive and registry/CDN
# throughput drifts over hours. If you run all C0 trials first and all C4 trials
# last, you have confounded condition with time-of-day and you cannot tell which
# one moved your numbers.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.26.0}"
OUT="${OUT:-$HERE/../results.jsonl}"
REPS="${REPS:-10}"
MODELS=(${MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B})
CONDS=(${CONDS:-C0 C1 C2 C3 C4})

# Build the full plan, then shuffle it.
plan=()
for m in "${MODELS[@]}"; do
  for c in "${CONDS[@]}"; do
    for ((r=1; r<=REPS; r++)); do plan+=("$m|$c|$r"); done
  done
done
mapfile -t plan < <(printf '%s\n' "${plan[@]}" | shuf)

echo "planned trials: ${#plan[@]}" >&2
i=0
for entry in "${plan[@]}"; do
  IFS='|' read -r model cond rep <<< "$entry"
  i=$((i+1))
  echo "[$i/${#plan[@]}] $cond $model rep=$rep" >&2

  # Conditions C2-C4 assume weights are already staged. Stage them once, outside
  # the timed path, so weight *download* never contaminates weight *load*.
  if [[ "$cond" != "C0" && "$cond" != "C1" ]]; then
    hf download "$model" >/dev/null 2>&1 || \
      huggingface-cli download "$model" >/dev/null 2>&1 || true
  fi

  sudo "$HERE/clear_caches.sh" "$cond" "$IMAGE" "$model"
  sudo "$HERE/coldstart.py" --model "$model" --image "$IMAGE" \
       --condition "$cond" --trial "$rep" \
       $( [[ "$cond" == "C3" || "$cond" == "C4" ]] && echo --mount-compile-cache ) \
       >> "$OUT" || echo "  trial FAILED (recorded)" >&2

  sleep 5
done

echo "done -> $OUT" >&2
