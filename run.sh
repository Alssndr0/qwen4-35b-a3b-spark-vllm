#!/usr/bin/env bash
# Qwen4-35B-A3B (RadixArk NVFP4) + DFlash2 on ONE DGX Spark, on vLLM: fetch and check the models, then serve an
# OpenAI-compatible API.
#   ./run.sh                     fetch (first run), check, boot, wait until healthy
#   PREPARE_ONLY=1 ./run.sh      fetch and check only; touches no container
#   DRY_RUN=1 ./run.sh           print the docker command; downloads and changes nothing
#   PORT=8000 HOST=127.0.0.1     where the API listens (HOST=0.0.0.0 exposes it on your network)
#   TARGET_DIR=/path DRAFT_DIR=/path   use model copies you already have (same revisions; checked by sha256)
# Needs: docker with the NVIDIA runtime, about 75 GB of disk (45 GB models, a 27 GB image), and no other GPU job.
set -euo pipefail
cd "$(dirname "$0")"
K="$(pwd)"

TARGET_REPO=RadixArk/Qwen4-35B-A3B-NVFP4
TARGET_REV=7d83fac3c8f038eebf69d6373e332853fb5001a7      # the revisions measured
DRAFT_REPO=RadixArk/Qwen4-35B-A3B-Dflash2
DRAFT_REV=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
IMAGE=myllmbox/qwen4-35b-a3b-vllm:v1@sha256:0ce8fa44f839e35f36d061eac777957f6a6a112efb13aace53304572237e6b34
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
NAME="${NAME:-qwen4-35b-a3b}"
TARGET_DIR="${TARGET_DIR:-$K/models/Qwen4-35B-A3B-NVFP4}"
DRAFT_DIR="${DRAFT_DIR:-$K/models/Qwen4-35B-A3B-Dflash2}"
CPUSET="${CPUSET:-5-9,15-19}"      # the GB10's ten Cortex-X925 cores; the other ten are slower A725 cores

# The environment and server flags, exactly as benchmarked (PATCHES.md says what each one does).
ENVS=(
  -e MBX_DEPTH_MODE=dynamic
  -e MBX_DEPTH_MIN=2
  -e MBX_DEPTH_START=7
  -e MBX_DEPTH_WINDOW=48
  -e MBX_DEPTH_PROMOTE=35,20
  -e MBX_DEPTH_DEMOTE=8,4
  -e 'MBX_DEPTH_CEIL=[4 -> 6, 8 -> 5]'
  -e MBX_DEPTH_SYNCFREE=1
  -e MBX_DFLASH_DRAFT_HEAD=nvfp4
  -e VLLM_USE_RUST_FRONTEND=1
  -e TORCH_CUDA_ARCH_LIST=12.1a
  -e FLASHINFER_CUDA_ARCH_LIST=12.1a
  -e TRITON_CACHE_DIR=/cache/triton
  -e PYTHONUNBUFFERED=1
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e MALLOC_MMAP_THRESHOLD_=65536
  -e MALLOC_TRIM_THRESHOLD_=131072
  -e 'VP_W8_DENSE=^(?!.*(visual|mtp)).*\.(linear_attn\.(in_proj_qkvz|out_proj)|self_attn\.(qkv_proj|o_proj)|mlp\.shared_expert\.(gate_up_proj|down_proj)|ple\.kv_proj|indexer\.index_qk_proj)$'
  -e VP_W8_LMHEAD=1
  -e VP_W8_HC=1
  -e VP_W8_HC_MAXM=128
  -e VP_DRAFT_HOT=/draftvocab/hot49152_mix.pt
  -e VP_PFC=1
  -e MBX_SIDECAR=1
  -e MBX_SMOOTH_FILE=/cache/mbx-smooth.json
  -e 'VP_W8_DRAFT=\.(fc|mlp\.(gate_up_proj|down_proj)|self_attn\.(qkv_proj|o_proj))$'
  -e VP_W8_DRAFT_MAXM=128
  -e VP_HCMIX=512,32,256,32,4,3
  -e 'VP_DA1B=1:3,16,16,32,4,1;2:3,16,16,32,4,1;4:3,16,8,32,4,1;8:3,64,4,32,4,2;12:2,32,1,64,4,2;64:2,32,1,64,4,2'
  -e VP_CV1=1
  -e VP_HD1=1
  -e 'VP_HD1_TABLE=16:8,256,4,1,32,4;32:8,256,8,1,16,4;64:4,256,8,0,32,4'
  -e VP_HD1_MAXM=64
  -e VP_GV3=4
  -e 'VP_W8_MID_EXTRA=24:256x8192=gemm,16,32,256,4,4|2048x2048=wide,32,512,4,2|2048x6144=wide,32,256,8,3|2560x2048=wide,32,512,8,2;48:256x8192=gemm,16,32,256,4,4|2048x2048=wide,64,256,8,3|2048x6144=wide,64,256,8,3|2560x2048=wide,32,128,8,3'
  -e VP_BCFREE=verify
)
ARGS=(
  --served-model-name qwen4-35b-a3b
  --trust-remote-code
  --max-model-len 300000
  --gpu-memory-utilization 0.80
  --engram-config '{"cpu_offload": false}'
  --kv-cache-dtype nvfp4
  --attention-config.indexer_kv_dtype fp8
  --moe-backend marlin
  --mamba-ssm-cache-dtype bfloat16
  --block-size 1344
  --max-num-seqs 16
  --max-num-batched-tokens 16384
  --async-scheduling
  --enable-prefix-caching
  --enable-prompt-tokens-details
  --disable-flashinfer-autotune
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --reasoning-parser qwen4
  --speculative-config '{"method":"dflash","model":"/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"rejection_sample_method":"block","draft_sample_method":"probabilistic","kv_cache_dtype":"bfloat16","attention_backend":"TRITON_ATTN"}'
  --use-replayssm
  --scheduler-cls mbx_sched.SmoothScheduler
)
# Data files this recipe adds, mounted read-only where the measured serve had them.
DATA=(
  -v "$K/files/data/hot49152_mix.pt:/draftvocab/hot49152_mix.pt:ro"
)

# The image's own entrypoint is replaced by files/apply.py: it checks the image's files by sha256, applies this recipe's
# changes (files/edits, files/modules, listed in files/manifest.json), checks the results, then runs `vllm serve`.
CMD=(docker run -d --name "$NAME" --gpus all --ipc=host ${CPUSET:+--cpuset-cpus "$CPUSET"} -p "$HOST:$PORT:8000"
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer-workspace -e VLLM_CACHE_ROOT=/cache/vllm-cache "${ENVS[@]}"
  -v "$K/cache:/cache"
  -v "$TARGET_DIR:/models/Qwen4-35B-A3B-NVFP4:ro" -v "$DRAFT_DIR:/models/Qwen4-35B-A3B-Dflash2:ro"
  -v "$K/files:/recipe/files:ro" "${DATA[@]}"
  --entrypoint python3 "$IMAGE" /recipe/files/apply.py
  /models/Qwen4-35B-A3B-NVFP4 --port 8000 "${ARGS[@]}")
if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p models cache
# The prefill pacing policy (off; see PATCHES.md, Prefill pacing). The serve re-reads this file when it changes; edit the copy in
# cache/ to change it live. A new copy is written only when cache/ has none.
[ -f cache/mbx-smooth.json ] || cp files/mbx-smooth.json cache/mbx-smooth.json

hf_get() {  # repo revision directory
  docker run --rm -e HF_TOKEN -v "$(dirname "$3"):/dl" --entrypoint python3 "$IMAGE" -c "
from huggingface_hub import snapshot_download; import subprocess
snapshot_download('$1', revision='$2', local_dir='/dl/$(basename "$3")')
subprocess.run(['chown', '-R', '$(id -u):$(id -g)', '/dl/$(basename "$3")'], check=False)"
}
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "· pulling the vLLM image (27 GB)"; docker pull -q "$IMAGE" >/dev/null; }
check() {  # sha256 of every model file against assets.sha256
  local ok=1
  while read -r sum path; do
    case "$path" in
      Qwen4-35B-A3B-NVFP4/*) f="$TARGET_DIR/${path#Qwen4-35B-A3B-NVFP4/}" ;;
      Qwen4-35B-A3B-Dflash2/*) f="$DRAFT_DIR/${path#Qwen4-35B-A3B-Dflash2/}" ;;
    esac
    [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sum" ] || { echo "✗ $path missing or different"; ok=0; }
  done < "$K/assets.sha256"
  [ $ok = 1 ]
}
STAMP="$K/models/.sha256-ok-$(echo "$TARGET_DIR $DRAFT_DIR" | sha256sum | cut -c1-12)"
if [ ! -f "$STAMP" ]; then
  [ -f "$TARGET_DIR/config.json" ] || { echo "· fetching $TARGET_REPO at the measured revision (44 GB, resumable)"; hf_get "$TARGET_REPO" "$TARGET_REV" "$TARGET_DIR"; }
  [ -f "$DRAFT_DIR/config.json" ] || { echo "· fetching $DRAFT_REPO at the measured revision (0.8 GB)"; hf_get "$DRAFT_REPO" "$DRAFT_REV" "$DRAFT_DIR"; }
  echo "· checking sha256 (a few minutes)"
  check || { echo "✗ checksum mismatch: delete the bad files and rerun"; exit 1; }
  touch "$STAMP"
fi
echo "· checking the image against this recipe's changes"
docker run --rm -v "$K/files:/recipe/files:ro" --entrypoint python3 "$IMAGE" /recipe/files/apply.py --check
[ -z "${PREPARE_ONLY:-}" ] || { echo "· prepared"; exit 0; }

cp_now=$(cat /proc/sys/vm/compaction_proactiveness 2>/dev/null || echo "?")
if [ "$cp_now" != 0 ]; then
  echo "· vm.compaction_proactiveness is $cp_now; this recipe was measured with 0 (see README, Host setting)"
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true
# Unified memory: the GPU allocates ordinary pages. Wait until a previous serve's memory is back, and keep the model
# files out of the page cache during the load, or the KV pool allocation can fail or the first request can hang.
for t in $(seq 0 5 120); do
  avail=$(awk '/^MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)
  [ "$avail" -ge 100 ] && break
  [ "$t" = 120 ] && { echo "✗ only ${avail} GiB available after 120 s (the serve needs about 100): is another GPU job running?"; exit 1; }
  sleep 5
done
evict() { find "$(readlink -f "$TARGET_DIR")" "$(readlink -f "$DRAFT_DIR")" -name '*.safetensors' -exec dd if={} iflag=nocache count=0 status=none \; 2>/dev/null || true; }
evict
"${CMD[@]}" >/dev/null
echo "· booting, about 3 minutes on a warm cache (the first boot compiles kernels for longer); ./view.sh follows the log"
for _ in $(seq 1 480); do
  evict
  if ! docker ps -q --filter "name=^$NAME\$" | grep -q .; then
    echo "✗ the server exited during boot. Last lines:"; docker logs --tail 40 "$NAME" 2>&1; exit 1
  fi
  if curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "✓ serving qwen4-35b-a3b at http://$HOST:$PORT/v1"; exit 0
  fi
  sleep 5
done
echo "✗ not healthy after 40 minutes; ./view.sh shows the log"; exit 1
