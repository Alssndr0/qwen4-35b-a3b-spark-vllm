#!/usr/bin/env bash
# Build your own draft vocabulary (the tokens the drafter may propose) from text your serve writes or code you work on,
# and see how much of it the shipped list covers. Then serve with it: DRAFT_VOCAB=/path/to/list.pt ./run.sh
#   ./draft-vocab.sh OUT.pt INPUT...   files or folders: .jsonl / .json chat logs (assistant turns only), other files as text
#   SIZE=49152                         list size (49,152 is the size measured; multiples of 128)
#   MIN_COUNT=2                        keep your tokens seen at least this often
#   NO_BASE=1                          fill with the lowest ids instead of the shipped list
#   CPUSET=0-4,10-14                   keep it off the cores a running serve uses
# Runs tools/draft_vocab.py in the recipe's image, without network, with your inputs read-only. Needs the models
# (./run.sh fetches them; TARGET_DIR=/path for a copy you already have).
set -euo pipefail
cd "$(dirname "$0")"
K="$(pwd)"
[ $# -ge 2 ] || { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
IMAGE=$(sed -n 's/^IMAGE=//p' run.sh)
TARGET_DIR="${TARGET_DIR:-$K/models/Qwen4-35B-A3B-NVFP4}"
[ -f "$TARGET_DIR/tokenizer-compat/tokenizer.json" ] || { echo "✗ no tokenizer in $TARGET_DIR (run ./run.sh once, or set TARGET_DIR)"; exit 1; }
OUT=$(realpath -m "$1"); shift
mkdir -p "$(dirname "$OUT")"
MOUNTS=(); INS=(); n=0
for i in "$@"; do
  [ -e "$i" ] || { echo "✗ $i not found"; exit 1; }
  MOUNTS+=(-v "$(realpath "$i"):/in/$n/$(basename "$i"):ro"); INS+=("/in/$n/$(basename "$i")"); n=$((n + 1))
done
docker run --rm --network none ${CPUSET:+--cpuset-cpus "$CPUSET"} --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$TARGET_DIR/tokenizer-compat:/tok:ro" -v "$K/files/data/hot49152_mix.pt:/base.pt:ro" -v "$K/tools:/tools:ro" \
  -v "$(dirname "$OUT"):/out" "${MOUNTS[@]}" --entrypoint python3 "$IMAGE" -I /tools/draft_vocab.py \
  --tokenizer /tok --base /base.pt --out "/out/$(basename "$OUT")" --size "${SIZE:-49152}" --min-count "${MIN_COUNT:-2}" \
  ${NO_BASE:+--no-base} "${INS[@]}"
echo "· serve with it: DRAFT_VOCAB=$OUT ./run.sh"
