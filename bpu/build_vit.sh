#!/usr/bin/env bash
# Vision encoder -> BPU .bin, start to finish (about an hour on a big server).   usage: build_vit.sh [H W]
set -euo pipefail
H=${1:-448}; WD=${2:-448}; P=$(cd "$(dirname "$0")" && pwd); W=${W:-$HOME/qwen35-x5}; cd "$W"; PY=venv-torch/bin/python; N=qwen35_vit_x5_${WD}x$H
"$PY" "$P/prepare_data.py" --dir data --size "$H" "$WD"
IMG=$(ls data/images/coco_*.jpg | head -1)
"$PY" "$P/export_onnx.py" --hf models/hf --out "bpu/$N.onnx" --size "$H" "$WD" --image "$IMG"
# O2: 0.9 s on the board. O1 compiles in 5 minutes but runs at 3.5 s; O3 takes many hours.
"$PY" "$P/make_config.py" --onnx "bpu/$N.onnx" --calib "data/calib_${H}x$WD" --name "$N" --out "bpu/$N" --opt O2 --jobs 32
mkdir -p "bpu/run_$N"; cd "bpu/run_$N"; PATH=$W/venv-mapper/bin:$PATH hb_mapper makertbin --model-type onnx --config "../$N/config.yaml"
ls -la "$W/bpu/$N/$N.bin"
