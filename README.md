# Camera Restore

Local photo detail restoration and edge-coherent clarity for Mac and Windows.
Your photos stay on your computer — nothing is uploaded.

Camera Restore rebuilds fine detail in phone and camera photos, keeps the original
color, contrast and light, and optionally applies a **Clarity** pass that sharpens
only real edges while smoothing grain in quiet areas.

## What you get

- **Camera Restore + Clarity** (recommended): rebuilds detail, then blends only
  edge-coherent detail and cleans up grain in smooth areas.
- **Camera Restore**: rebuilds fine detail and preserves the original color/light.
- Supports HEIC/HEIF, JPEG, PNG, TIFF, WebP and BMP; originals are never changed.
- Detects the fastest engine automatically: **Apple GPU (Metal/MPS)** on Apple
  Silicon, **NVIDIA GPU (CUDA)** on PCs, or CPU as a fallback.
- First-run setup is a small downloader app: it detects your hardware, lets you
  choose folders, then downloads the Python runtime, PyTorch and the AI models
  automatically. Nothing heavy is bundled inside the installer itself.

## Install (for users)

1. Download the installer for your computer from the GitHub Releases page:
   - Mac: `CameraRestore-Setup-macOS.zip` (unzip it and open **Camera Restore Setup.app**)
   - Windows: `CameraRestore-Setup-Windows.exe`
2. Run it. The setup wizard shows what hardware it found, then asks you to pick:
   - **App & runtime folder** — where the app's Python runtime and support files live
   - **AI models download folder** — about 1.8 GB of models are downloaded there for you
   - **Restored photos folder** — where finished copies are saved (changeable later in the app)
3. Click **Install**. Setup downloads only what this computer needs (~2.7 GB on an
   Apple Silicon Mac; ~4.9 GB on a Windows PC with an NVIDIA GPU) and verifies
   every model file's SHA-256 checksum.
4. When it finishes, click **Open Camera Restore**. Later, launch it from
   Applications (Mac) or the Desktop / Start Menu shortcut (Windows).

To change folders later, run **Camera Restore --wizard** (or open **Camera Restore
Setup** again).

### Requirements

| | Mac | Windows PC |
| --- | --- | --- |
| System | macOS 11+ on Apple Silicon (Intel supported via CPU) | Windows 10/11 64-bit |
| Graphics | Apple GPU via Metal/MPS | NVIDIA RTX GPU with a driver supporting CUDA 12.4 (driver 550.54.14 or newer); CPU fallback if none |
| Memory | 8 GB RAM minimum, 16 GB recommended | 8 GB RAM minimum, 16 GB recommended |
| Free disk | about 4 GB for setup + models | about 9 GB for CUDA runtime + models |
| VRAM (PC) | shared memory | 4.2 GB free minimum for 512 px tiles; 8 GB recommended |

An internet connection is required during first-run setup.

## Using the app

1. Add one or more photos.
2. Pick a mode (**Camera Restore + Clarity** is the default).
3. Choose the folder for restored copies if you want a different one.
4. Click **Restore Photos**. Files are saved as `<name>_Clear.jpg` (or `.png`
   for PNG inputs) or `<name>_Enhanced.jpg` for the plain Restore mode; existing
   files are never overwritten (`_2`, `_3`, … are added if needed).

The window shows the detected device and progress. A status line and log are
written under the app's install folder if anything goes wrong.

## Command line

Inside the installed runtime (or any Python environment with the package and
models):

```bash
camera-restore --check                       # setup status + selected device
camera-restore photo.heic --mode clarity     # saves to your configured photos folder
camera-restore a.jpg b.png --out ./restored --mode restore --json
camera-restore --gui                         # open the desktop window
```

Install without a window (used for automation and tests):

```bash
python -m camera_restore.bootstrap --install-dir DIR --models-dir DIR --output-dir DIR
```

## How it works

- Engine: one-step PiSA-SR restoration using the Stable Diffusion 2.1 UNet + VAE
  with an empty prompt embedding, tiled with feathered overlap. Tile size is
  chosen from free GPU memory with automatic retry at smaller tiles on OOM.
- Color light lock: low-frequency luminance/chroma from the model output is
  replaced by the original photo's, keeping only fine detail from the model
  (chroma detail limited to 30%).
- Face guard: YuNet detects small faces (under 140 px) and keeps 65% of the
  original face pixels so faces are not redrawn unfaithfully.
- Clarity pass: CPU OpenCV edge-coherent blend. Pixels where detail in the
  original and restored images is correlated and textured get up to 85% of the
  restored detail; quiet areas use a bilateral-denoised source.
- Small photos are upscaled up to 4×; images up to 2048 px long edge are scaled
  to at most 2560 px; larger photos keep their size.
- MPS runs the UNet in float16 and the VAE in float32 for numerical stability;
  CUDA uses bfloat16 when supported (else float16); CPU uses float32.

## Project layout

```
src/camera_restore/
  engine.py      PiSA-SR restore, color lock, face guard, clarity blend, saving
  hardware.py    device detection (CUDA / MPS / CPU), tile selection, probes
  models.py      model manifest, checksums, bundled small assets, downloads
  net.py         resumable HTTP downloads with retries and hash checks
  paths.py       config + folder layout (install/models/output)
  bootstrap.py   automatic setup (uv, Python 3.12, PyTorch, app, models, launchers)
  wizard.py      first-run Tkinter setup wizard
  app.py         Tkinter main window
  cli.py         command-line interface
  launcher.py    packaged-app entry: wizard on first run, app afterwards
  assets/        small bundled configs, prompt embedding, face model, icon
installer/       entry point and app icons
scripts/         icon generator + macOS and Windows build scripts
tests/           unit tests + gated real-model tests
```

## Development

Run the tests with the project virtual environment (uses only stdlib `unittest`):

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

After a real setup, run the heavy end-to-end tests (deep model hash check +
real CPU restore and clarity inference — CPU-only so a busy GPU is never touched):

```bash
CAMERA_RESTORE_HEAVY=1 PYTHONPATH=src python -m unittest tests.test_engine -v
```

Build the small installer apps (they embed only the app code and tiny assets;
all heavy pieces are downloaded on first run):

```bash
bash scripts/build_mac.sh          # -> dist/CameraRestore-Setup-macOS.zip
powershell -File scripts/build_windows.ps1   # -> dist\CameraRestore-Setup-Windows.exe
```

### Configuration and overrides

Config lives at:

- Mac: `~/Library/Application Support/CameraRestore/config.json`
- Windows: `%LOCALAPPDATA%\CameraRestore\config.json`

It stores `install_dir` (app runtime), `models_dir` (AI model downloads) and
`output_dir` (restored photos). Environment overrides for development/tests:
`CAMERA_RESTORE_HOME`, `CAMERA_RESTORE_MODELS`, `CAMERA_RESTORE_APPS_DIR`,
`CAMERA_RESTORE_TORCH_INDEX`, `CAMERA_RESTORE_CUDA`.

## Credits and license

Camera Restore is released under the Apache 2.0 license (see `LICENSE`).
Third-party components, model sources and licenses are listed in
`THIRD_PARTY_NOTICES.md`.
