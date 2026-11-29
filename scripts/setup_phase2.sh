#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
base_python=${PHASE2_PYTHON:-python3.13}
"$base_python" -B -c 'import platform, sys, sysconfig; assert sys.platform == "darwin" and platform.machine() == "arm64" and sys.version_info[:2] == (3, 13) and not sysconfig.get_config_var("Py_GIL_DISABLED"), "Use native standard CPython 3.13 on Apple Silicon"'
(
    cd voice_runtime
    shasum -a 256 -c SHA256SUMS
    shasum -a 256 -c phase13b/SHA256SUMS.supplemental
)
if [ ! -x .venv-face/bin/python ]; then
    "$base_python" -m venv .venv-face
fi
if [ -n "${PHASE2_FACE_WHEELS:-}" ]; then
    set -- --no-index --find-links "$PHASE2_FACE_WHEELS"
else
    set --
fi
.venv-face/bin/python -m pip --disable-pip-version-check install --only-binary=:all: "$@" -r requirements.txt
.venv-face/bin/python -m pip check
if [ ! -x .venv-voice/bin/python ]; then
    "$base_python" -m venv .venv-voice
fi
.venv-voice/bin/python -m pip --isolated --disable-pip-version-check --no-cache-dir install \
    --no-index --only-binary=:all: \
    --find-links voice_runtime/data/phase11/macos-wheels \
    --find-links voice_runtime/phase13b/supplemental-wheels \
    -r voice_runtime/outputs/phase11/requirements.inference.txt \
    -r voice_runtime/phase13b/requirements.python313.txt
.venv-voice/bin/python -m pip check
