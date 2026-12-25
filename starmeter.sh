#!/bin/bash
# Find and measure the nanostars of a folder: ./starmeter.sh IMAGES OUT [CHECKPOINT]
# OUT/stars.json      outlines (COCO)
# OUT/branches.csv    one row per branch, in px and nm; the column "doubtful" says which lengths to check
# OUT/overlays/       pictures with the measured branches
# OUT/annotator.json  project for annotator/serve.py, to correct the outlines
set -e
here="$(cd "$(dirname "$0")" && pwd)"; images="$1"; out="$2"; python="${PYTHON:-python}"
mkdir -p "$out"
"$python" "$here/src/m2f_pipeline.py" --ckpt "${3:-$here/models/final/detector}" --images-dir "$images" --out "$out/stars.json"
"$python" "$here/utils/branch_length.py" --coco "$out/stars.json" --images-dir "$images" --all --out "$out/overlays" --csv "$out/branches.csv"
"$python" "$here/utils/predictions_to_via.py" --pred "$out/stars.json" --out "$out/annotator.json"
