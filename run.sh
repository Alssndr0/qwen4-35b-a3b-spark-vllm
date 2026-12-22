#!/usr/bin/env bash
# Qwen4-35B-A3B (RadixArk NVFP4) + DFlash2 on ONE DGX Spark, on vLLM: fetch and check the models, then serve an
# OpenAI-compatible API.
#   ./run.sh                     fetch (first run), check, boot, wait until healthy
#   PREPARE_ONLY=1 ./run.sh      fetch and check only; touches no container
#   DRY_RUN=1 ./run.sh           print the docker command; downloads and changes nothing
#   PORT=8000 HOST=127.0.0.1     where the API listens (HOST=0.0.0.0 exposes it on your network)
#   GPU_UTIL=0.80                share of memory the serve takes (lower leaves room for other apps; smaller KV pool)
#   TARGET_DIR=/path DRAFT_DIR=/path   use model copies you already have (same revisions; checked by sha256)
#   WEIGHTS_DIR=/path           where this recipe's own weight files are kept (default models/spark-weights)
#   DRAFT_VOCAB=/path/list.pt   the tokens the drafter may propose (default files/data/hot49152_mix.pt, picked for code;
#                               ./draft-vocab.sh builds one from your own text; off = the full vocabulary, slower drafts)
# Needs: docker with the NVIDIA runtime, about 95 GB of disk (66 GB of weights, a 27 GB image), and no other GPU job.
set -euo pipefail
cd "$(dirname "$0")"
K="$(pwd)"

TARGET_REPO=RadixArk/Qwen4-35B-A3B-NVFP4
TARGET_REV=7d83fac3c8f038eebf69d6373e332853fb5001a7      # the revisions measured
DRAFT_REPO=RadixArk/Qwen4-35B-A3B-Dflash2
DRAFT_REV=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
# This recipe's own weight files: the target's dense layers, head and experts, quantized with GPTQ (PATCHES.md, Weights).
WEIGHTS_URL=https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm/releases/download/weights-1
IMAGE=myllmbox/qwen4-35b-a3b-vllm:v1@sha256:0ce8fa44f839e35f36d061eac777957f6a6a112efb13aace53304572237e6b34
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
NAME="${NAME:-qwen4-35b-a3b}"
TARGET_DIR="${TARGET_DIR:-$K/models/Qwen4-35B-A3B-NVFP4}"
DRAFT_DIR="${DRAFT_DIR:-$K/models/Qwen4-35B-A3B-Dflash2}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$K/models/spark-weights}"
GPU_UTIL="${GPU_UTIL:-0.80}"
CPUSET="${CPUSET:-5-9,15-19}"      # the GB10's ten Cortex-X925 cores; the other ten are slower A725 cores
DRAFT_VOCAB="${DRAFT_VOCAB:-$K/files/data/hot49152_mix.pt}"

# The environment and server flags, exactly as benchmarked (PATCHES.md says what each one does).
ENVS=(
  -e MBX_DEPTH_MODE=dynamic
  -e MBX_DEPTH_MIN=2
  -e MBX_DEPTH_START=7
  -e MBX_DEPTH_WINDOW=48
  -e MBX_DEPTH_PROMOTE=35,20
  -e MBX_DEPTH_DEMOTE=0,0
  -e 'MBX_DEPTH_CEIL=[4 -> 7, 8 -> 7]'
  -e VP_COPY_MIN=5
  -e VP_CUT_TAU=0.09,4:0.15
  -e MBX_DFLASH_DRAFT_SCALE=1.15
  -e VP_DRAFT_PAIR=0.85
  -e VP_DRAFT_TOP_P=0.92
  -e MBX_DEPTH_SYNCFREE=1
  -e MBX_DFLASH_DRAFT_HEAD=nvfp4
  -e VLLM_USE_RUST_FRONTEND=1
  -e TORCH_CUDA_ARCH_LIST=12.1a
  -e FLASHINFER_CUDA_ARCH_LIST=12.1a
  -e TRITON_CACHE_DIR=/cache/triton
  -e VP_CUTE_CACHE=/cache/cutedsl
  -e PYTHONUNBUFFERED=1
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e MALLOC_MMAP_THRESHOLD_=65536
  -e MALLOC_TRIM_THRESHOLD_=131072
  -e 'VP_W8_DENSE=^(?!.*(visual|mtp)).*\.(linear_attn\.(in_proj_qkvz|out_proj)|self_attn\.(qkv_proj|o_proj)|mlp\.shared_expert\.(gate_up_proj|down_proj)|ple\.kv_proj|indexer\.index_qk_proj)$'
  -e VP_W8_LMHEAD=1
  -e VP_WEIGHTS=/spark-weights
  -e VP_HEAD_K=256
  -e VP_HEAD_LOW_K=512
  -e VP_COMPACT=1
  -e VP_DRAFT_BITS=5
  -e VP_STATE_STREAM=1
  -e VP_GROUP_META=1
  -e VP_W8_HC=1
  -e VP_W8_HC_MAXM=128
  -e VP_PFC=1
  -e MBX_SIDECAR=1
  -e MBX_SMOOTH_FILE=/cache/mbx-smooth.json
  -e VP_HCMIX=512,32,256,32,4,3
  -e 'VP_DA1B=1:3,16,16,32,4,1;2:3,16,16,32,4,1;4:3,16,8,32,4,1;8:3,64,4,32,4,2;12:2,32,1,64,4,2;64:2,32,1,64,4,2'
  -e VP_CV1=1
  -e VP_HD1=1
  -e 'VP_HD1_TABLE=16:8,256,4,1,32,4;32:8,256,8,1,16,4;64:4,256,8,0,32,4'
  -e VP_HD1_MAXM=64
  -e VP_GV3=4
  -e 'VP_W8_MID_EXTRA=24:256x8192=gemm,16,32,256,4,4|2048x2048=wide,32,512,4,2|2048x6144=wide,32,256,8,3|2560x2048=wide,32,512,8,2;48:256x8192=gemm,16,32,256,4,4|2048x2048=wide,64,256,8,3|2048x6144=wide,64,256,8,3|2560x2048=wide,32,128,8,3'
  -e VP_BCFREE=verify
  -e VP_PF=det,gnz,hcf,hcft,wf,qsa4,qsalo
  -e VP_PF_LIVE=
  -e VP_PF_DOWN=64,64,4,3
  -e VP_PF_MIX=32,256,32,4,3
  -e VP_PF_DET_BR=1
  -e VP_PF_DET_WARPS=8
  -e VP_PF_QSA_DIR=/recipe/files/kernels/pf-qsa
  -e PF_QSA_SO=/pfk/pf-qsa/libpfqsa.so
  -e PF_QSA_SO_G4=/pfk/pf-qsa/libpfqsa_g4.so
  -e VP_PF_HCF_MINM=1024
  -e VP_PF_QSA_LO=512
  -e PF_QSA_MIN_ROWS=512
  -e HUMMING_CACHE_DIR=/cache/humming
  -e VP_PMU_DFLASH=1
  -e VP_PMU_NOSPLIT=1
  -e VP_RR=1
  -e VP_RR_MAXLEN=300000
  -e VP_JX=1
  -e VP_RR_SPARES=2
  -e VP_XB=1
)
ARGS=(
  --served-model-name qwen4-35b-a3b
  --trust-remote-code
  --load-format instanttensor
  --max-model-len 300000
  --gpu-memory-utilization "$GPU_UTIL"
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
  --prefix-match-unit 64
  --enable-scale-out
)
# The draft vocabulary (VP_DRAFT_HOT), mounted read-only. DRAFT_VOCAB=off leaves it out: the drafter then scores its
# full vocabulary (slower draft head; on code the shipped list is faster).
DATA=()
if [ "$DRAFT_VOCAB" != off ]; then
  [ -f "$DRAFT_VOCAB" ] || { echo "✗ DRAFT_VOCAB: $DRAFT_VOCAB not found"; exit 1; }
  ENVS+=(-e VP_DRAFT_HOT=/draftvocab/hot.pt)
  DATA=(-v "$(realpath "$DRAFT_VOCAB"):/draftvocab/hot.pt:ro")
fi

# This recipe's own CUDA kernel (files/kernels, see PATCHES.md) is built from source once, inside the image (its nvcc;
# no GPU needed), into cache/kernels/<hash of their sources>, which the serve mounts read-only at /pfk.
KH=$(cd "$K/files/kernels" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-12)
KB="$K/cache/kernels/$KH"

# The image's own entrypoint is replaced by files/apply.py: it checks the image's files by sha256, applies this recipe's
# changes (files/edits, files/modules, listed in files/manifest.json), checks the results, then runs `vllm serve`.
CMD=(docker run -d --name "$NAME" --gpus all --ipc=host ${CPUSET:+--cpuset-cpus "$CPUSET"} -p "$HOST:$PORT:8000"
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer-workspace -e VLLM_CACHE_ROOT=/cache/vllm-cache "${ENVS[@]}"
  -v "$K/cache:/cache"
  -v "$TARGET_DIR:/models/Qwen4-35B-A3B-NVFP4:ro" -v "$DRAFT_DIR:/models/Qwen4-35B-A3B-Dflash2:ro"
  -v "$WEIGHTS_DIR:/spark-weights:ro"
  -v "$K/files:/recipe/files:ro" -v "$KB:/pfk:ro" "${DATA[@]}"
  --entrypoint python3 "$IMAGE" /recipe/files/apply.py
  /models/Qwen4-35B-A3B-NVFP4 --port 8000 "${ARGS[@]}")
if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p models cache
# The prefill pacing policy (shipped on; see PATCHES.md, Prefill pacing). The serve re-reads this file when it changes; edit the copy in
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
      spark-weights/*) f="$WEIGHTS_DIR/${path#spark-weights/}" ;;
    esac
    [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sum" ] || { echo "✗ $path missing or different"; ok=0; }
  done < "$K/assets.sha256"
  [ $ok = 1 ]
}
STAMP="$K/models/.sha256-ok-$({ echo "$TARGET_DIR $DRAFT_DIR $WEIGHTS_DIR"; cat "$K/assets.sha256"; } | sha256sum | cut -c1-12)"
if [ ! -f "$STAMP" ]; then
  [ -f "$TARGET_DIR/config.json" ] || { echo "· fetching $TARGET_REPO at the measured revision (47 GB, resumable)"; hf_get "$TARGET_REPO" "$TARGET_REV" "$TARGET_DIR"; }
  [ -f "$DRAFT_DIR/config.json" ] || { echo "· fetching $DRAFT_REPO at the measured revision (0.8 GB)"; hf_get "$DRAFT_REPO" "$DRAFT_REV" "$DRAFT_DIR"; }
  mkdir -p "$WEIGHTS_DIR"
  while read -r _ path; do
    case "$path" in spark-weights/*) ;; *) continue ;; esac
    f="$WEIGHTS_DIR/${path#spark-weights/}"
    [ -f "$f" ] && continue
    echo "· fetching ${path#spark-weights/} from this repository's release"
    curl -fL --retry 5 --retry-delay 5 -C - -o "$f.part" "$WEIGHTS_URL/${path#spark-weights/}" && mv "$f.part" "$f" || { echo "✗ download failed; rerun to resume"; exit 1; }
  done < "$K/assets.sha256"
  echo "· checking sha256 (a few minutes)"
  check || { echo "✗ checksum mismatch: delete the bad files and rerun"; exit 1; }
  touch "$STAMP"
fi
echo "· checking the image against this recipe's changes"
docker run --rm -v "$K/files:/recipe/files:ro" --entrypoint python3 "$IMAGE" /recipe/files/apply.py --check
kbuild() {  # NAME CMD...: runs CMD in the image with files/kernels/NAME at /k and cache/kernels/<hash>/NAME at /out
  local name=$1; shift
  mkdir -p "$KB/$name"
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e MAX_JOBS=1 -e TORCH_CUDA_ARCH_LIST=12.0 \
    -v "$K/files/kernels/$name:/k:ro" -v "$KB/$name:/out" --entrypoint env "$IMAGE" "$@" > "$KB/$name/build.log" 2>&1 \
    || { echo "✗ building $name failed; the log is $KB/$name/build.log"; exit 1; }
}
if [ ! -f "$KB/ok" ]; then
  echo "· building this recipe's CUDA kernel (first run only, a minute or two)"
  kbuild pf-qsa PF_QSA_BUILD=/tmp/pfqsa python3 -I -c 'import shutil, sys; sys.path.insert(0, "/k"); import pfqsa
shutil.copy(pfqsa.build(), "/out/libpfqsa.so")
shutil.copy(pfqsa.build(units=pfqsa.UNITS_G4, deps=pfqsa.DEPS_G4, name="libpfqsa_g4.so"), "/out/libpfqsa_g4.so")'
  touch "$KB/ok"
fi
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
evict() { find "$(readlink -f "$TARGET_DIR")" "$(readlink -f "$DRAFT_DIR")" "$(readlink -f "$WEIGHTS_DIR")" -name '*.safetensors' -exec dd if={} iflag=nocache count=0 status=none \; 2>/dev/null || true; }
evict
"${CMD[@]}" >/dev/null
echo "· booting, about 1.5 minutes on a warm cache (the first boot compiles kernels, about 4 minutes); ./view.sh follows the log"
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
