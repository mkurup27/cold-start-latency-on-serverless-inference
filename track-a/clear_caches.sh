#!/usr/bin/env bash
# clear_caches.sh — put the Droplet into a defined cache state before a trial.
#
# There are FOUR independent caches that each hide a chunk of cold start. If you
# do not control all four, your "cold" number is silently warm:
#
#   1. Docker image layers      /var/lib/docker
#   2. Model weights on disk    ~/.cache/huggingface
#   3. vLLM compile artifacts   ~/.cache/vllm  (torch.compile / Inductor / Triton)
#   4. OS page cache            weights "on disk" may actually be in RAM
#
# Usage:  sudo ./clear_caches.sh C0 [IMAGE] [MODEL]
set -euo pipefail

COND="${1:?usage: clear_caches.sh C0|C1|C2|C3|C4 [image] [model]}"
IMAGE="${2:-vllm/vllm-openai:v0.26.0}"
MODEL="${3:-Qwen/Qwen3-4B}"

HF_CACHE="${HF_CACHE:-/root/.cache/huggingface}"
MODEL_DIR="$HF_CACHE/hub/models--${MODEL//\//--}"

drop_page_cache() { sync; echo 3 > /proc/sys/vm/drop_caches; }
drop_image()      { docker rmi -f "$IMAGE" >/dev/null 2>&1 || true; }
drop_weights()    { rm -rf "$MODEL_DIR"; }
drop_compile()    { docker volume rm -f trackb-vllm-cache >/dev/null 2>&1 || true; }

docker rm -f "$(docker ps -aq --filter 'name=trackb-')" >/dev/null 2>&1 || true

case "$COND" in
  # Upper bound. Nothing on the box. Closest analogue to a brand-new node.
  C0) drop_image; drop_weights; drop_compile; drop_page_cache ;;

  # Image baked into the node; weights + compile cold.
  C1) drop_weights; drop_compile; drop_page_cache ;;

  # Image + weights local (shared weight volume); compile cold.
  # This is the most realistic model of a well-run serverless fleet.
  C2) drop_compile; drop_page_cache ;;

  # Everything on disk, page cache dropped. Isolates disk->VRAM + compile-cache hit.
  C3) drop_page_cache ;;

  # Floor. Everything warm including page cache. Nothing here is a cold start;
  # it is the irreducible cost of starting the process at all.
  C4) : ;;

  *) echo "unknown condition: $COND" >&2; exit 2 ;;
esac

# Persistence mode matters and is almost always overlooked: without it the
# driver tears down between CUDA clients and the next context creation pays for
# reinitialisation. Record it either way; flip it deliberately as an ablation.
nvidia-smi -pm "${PERSISTENCE:-1}" >/dev/null 2>&1 || true

echo "condition=$COND image=$IMAGE model=$MODEL persistence=${PERSISTENCE:-1}" >&2
free -h | sed -n '1,2p' >&2
