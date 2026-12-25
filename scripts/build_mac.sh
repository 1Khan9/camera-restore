#!/bin/bash
# Build the macOS Camera Restore Setup.app (small installer/launcher).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON312:-/Library/Frameworks/Python.framework/Versions/3.12/bin/python3}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3.12 || command -v python3)"
fi

VENV="$ROOT/build/build-venv"
mkdir -p "$ROOT/build"
if [ ! -x "$VENV/bin/python" ]; then
  "$PY" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --disable-pip-version-check -q --upgrade pip
"$VENV/bin/python" -m pip install --disable-pip-version-check -q "pyinstaller==6.22.3" "certifi>=2024.2.2" "setuptools>=68" "wheel" "pillow>=11"

"$VENV/bin/python" scripts/generate_icons.py

rm -rf "$ROOT/build/wheelhouse"
mkdir -p "$ROOT/build/wheelhouse"
"$VENV/bin/python" -m pip wheel --disable-pip-version-check -q --no-deps --wheel-dir "$ROOT/build/wheelhouse" "$ROOT"
WHEEL="$(ls "$ROOT"/build/wheelhouse/camera_restore-*.whl | head -1)"
echo "Built wheel: $WHEEL"

rm -rf "$ROOT/build/pyinstaller" "$ROOT/dist/Camera Restore Setup.app" "$ROOT/dist/CameraRestore-Setup-macOS.zip"
mkdir -p "$ROOT/build/pyinstaller"

"$VENV/bin/python" -m PyInstaller \
  --noconfirm --clean --onefile --windowed \
  --name "Camera Restore Setup" \
  --icon "$ROOT/installer/AppIcon.icns" \
  --osx-bundle-identifier com.1khan9.camera-restore-setup \
  --paths "$ROOT/src" \
  --workpath "$ROOT/build/pyinstaller/work" \
  --specpath "$ROOT/build/pyinstaller" \
  --distpath "$ROOT/dist" \
  --add-data "$WHEEL:wheels" \
  --add-data "$ROOT/src/camera_restore/assets:camera_restore/assets" \
  --add-data "$ROOT/installer/AppIcon.icns:resources" \
  --add-data "$ROOT/installer/AppIcon.ico:resources" \
  --collect-data certifi \
  --exclude-module torch --exclude-module diffusers --exclude-module cv2 \
  --exclude-module numpy --exclude-module PIL --exclude-module transformers \
  --exclude-module huggingface_hub --exclude-module safetensors \
  "$ROOT/installer/entry.py"

APP="$ROOT/dist/Camera Restore Setup.app"
BIN="$APP/Contents/MacOS/Camera Restore Setup"
"$BIN" --version
"$BIN" --diag

ditto -c -k --keepParent "$APP" "$ROOT/dist/CameraRestore-Setup-macOS.zip"
echo "Built: $APP"
echo "Archive: $ROOT/dist/CameraRestore-Setup-macOS.zip"
ls -lh "$ROOT/dist/CameraRestore-Setup-macOS.zip"
