#!/usr/bin/env bash
# Run Qwen3.5-0.8B on the RDK X5: text on the CPU (llama.cpp), images on the BPU.
#   run.sh chat                      interactive chat
#   run.sh ask "question"            one answer, then exit
#   run.sh see photo.jpg "question"  ask about a picture
#   run.sh serve [port]              OpenAI-compatible server on 127.0.0.1 (HOST=0.0.0.0 to expose it)
#   run.sh bench                     speed of the text model
# Environment: MODEL, VIT (comma-separated BPU models), THREADS (8), CTX (4096), THINK=1 to let the model reason first, CPU_VISION=1 to skip the BPU.
set -euo pipefail
D=${QWEN_DIR:-$(cd "$(dirname "$(readlink -f "$0")")" && pwd)}
B=$D/bin/a55
MODEL=${MODEL:-$D/models/qwen3.5-0.8b-x5-s8.gguf}
[ -f "$MODEL" ] || MODEL=$D/models/Qwen3.5-0.8B-Q4_0.gguf
MMPROJ=$D/models/mmproj-F16.gguf
# every compiled size; each picture uses the one with the closest aspect ratio
VIT=${VIT:-$(ls "$D"/models/qwen35_vit_x5_*x*.bin 2>/dev/null | paste -sd, -)}
COMMON=(-m "$MODEL" -t "${THREADS:-8}" -c "${CTX:-4096}")
THINKING=(--reasoning off); [ "${THINK:-0}" = 1 ] && THINKING=(--reasoning on)
if [ "${CPU_VISION:-0}" != 1 ] && [ -n "$VIT" ]; then export MTMD_BPU_VIT=$VIT; fi

cmd=${1:-chat}; shift || true
case $cmd in
  chat)  exec "$B/llama-cli" "${COMMON[@]}" "${THINKING[@]}" "$@" ;;
  ask)   exec "$B/llama-cli" "${COMMON[@]}" "${THINKING[@]}" -st --no-display-prompt -n "${N:-512}" -p "$1" < /dev/null ;;
  see)   # a one-off question needs only the model that fits this picture; loading all of them takes 12 s more
         if [ -n "${MTMD_BPU_VIT:-}" ]; then MTMD_BPU_VIT=$(python3 - "$1" "$MTMD_BPU_VIT" 2>/dev/null <<'PY' || echo "$MTMD_BPU_VIT"
import math, re, sys
from PIL import Image
w, h = Image.open(sys.argv[1]).size
size = lambda f: [int(v) for v in re.search(r"(\d+)x(\d+)\.bin$", f).groups()]
print(min(sys.argv[2].split(","), key=lambda f: abs(math.log(size(f)[0] / size(f)[1]) - math.log(w / h))))
PY
); fi
         "$B/llama-mtmd-cli" "${COMMON[@]}" --mmproj "$MMPROJ" --no-warmup --jinja --chat-template "$(cat "$D/no_think.jinja")" --temp "${TEMP_:-0.2}" -n "${N:-256}" -lv 4 \
           --image "$1" -p "${2:-描述一下这张图片。}" < /dev/null \
           2> >(sed -unE 's/\x1b\[[0-9;]*m//g; s/.*(vision: [0-9]+x.*)/[\1]/p; s/.*(bpu: .*failed.*)/[\1]/p; /^error/p; s/.*  eval time = .*, *([0-9.]+) tokens per second.*/[text: \1 tokens per second]/p' >&2)
         sleep 0.3 ;;
  serve) exec "$B/llama-server" "${COMMON[@]}" "${THINKING[@]}" --mmproj "$MMPROJ" --alias "${NAME:-Qwen3.5-0.8B}" --no-warmup -np 1 --host "${HOST:-127.0.0.1}" --port "${1:-8080}" ;;
  bench) exec "$B/llama-bench" -m "$MODEL" -t 4,8 -p 128 -n 32 -r 3 ;;
  *) sed -n 2,9p "$0"; exit 1 ;;
esac
