#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
exec .venv-face/bin/python -B -m facial_attendance.ui.webcam_app \
    --local-workspace --experimental-multimodal --detector yunet \
    --face-checkpoint artifacts/models/recognition/face-recognition-resnet18.pt \
    --emotion-checkpoint artifacts/models/emotion/best.pt "$@"
