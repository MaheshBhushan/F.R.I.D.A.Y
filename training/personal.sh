#!/usr/bin/env bash
# Retrain both wake models with the user's own recordings added.
#
# Needs the synthetic pipeline's clips (run.sh) and ~/.friday/wake-tune/*.wav
# from `friday tune-wake record`. Arguments go to personal.py (for example
# --exclude friday:5). Installs nothing: compare the verify output with
# `verify.py --model models/prev/<target>.onnx`, then run install_models.py.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv-train/bin/python

$PY personal.py "$@"
for t in friday hey_friday; do
  echo "== features: $t =="
  # Every group, not only the new clips: features.py lays the room recording
  # under every window, so all of them change when the recording does.
  rm -f "features/$t"/*.npy
  nice -n 10 $PY features.py --target "$t" --mode both
  echo "== train: $t =="
  nice -n 10 $PY train_head.py --target "$t"
  echo "== verify: $t =="
  nice -n 10 $PY verify.py --target "$t" || echo "VERIFY FAILED: $t"
done
echo "== PERSONAL TRAINING COMPLETE =="
