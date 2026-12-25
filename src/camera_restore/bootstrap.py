"""One-click setup: fetch uv, Python, packages, launchers and AI models."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

from . import __version__, hardware, models, net, paths

UV_VERSION = "0.14.0"
PYTHON_VERSION = "3.12"
CREATE_NO_WINDOW = hardware.CREATE_NO_WINDOW

ProgressFn = Callable[[int, str], None]
LogFn = Callable[[str], None]
CancelFn = Callable[[], bool]


class SetupError(RuntimeError):
    """A user-facing setup failure."""


class SetupCancelled(RuntimeError):
    """Raised when the user cancels setup."""


def _say(progress: ProgressFn | None, percent: int, message: str) -> None:
    if progress is not None:
        progress(max(0, min(100, int(percent))), message)


def _log(log: LogFn | None, message: str) -> None:
    if log is not None and message:
        log(message)


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Copy the environment without inherited Python overrides."""
    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX"):
        env.pop(name, None)
    if extra:
        env.update(extra)
    return env


def _run_capture(cmd: list[str], env: dict[str, str] | None = None,
                 timeout: float = 60.0) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", stdin=subprocess.DEVNULL, env=env, timeout=timeout,
                          creationflags=CREATE_NO_WINDOW)


def _run_stream(cmd: list[str], env: dict[str, str], log: LogFn | None,
                cancel: CancelFn | None, cwd: str | None = None,
                timeout: float = 3600.0) -> None:
    """Run a command, forwarding output lines to log, with cancellation and a hard timeout."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                            errors="replace", bufsize=1, env=env, cwd=cwd,
                            creationflags=CREATE_NO_WINDOW)

    def reader() -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                text = line.rstrip()
                if text:
                    _log(log, text)
        except (OSError, ValueError):
            pass

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    started = time.monotonic()
    try:
        while proc.poll() is None:
            if cancel is not None and cancel():
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                raise SetupCancelled("setup cancelled")
            if time.monotonic() - started > timeout:
                proc.kill()
                proc.wait(timeout=5)
                raise SetupError(f"command timed out: {cmd[0]}")
            time.sleep(0.1)
    finally:
        thread.join(timeout=5)
    if proc.returncode != 0:
        raise SetupError(f"command failed (exit {proc.returncode}): {' '.join(cmd[:3])}…")


def uv_binary(install_dir: Path | str) -> Path:
    """Return the path of the uv helper binary inside install_dir."""
    return Path(install_dir) / "bin" / ("uv.exe" if os.name == "nt" else "uv")


def _uv_archive_info() -> tuple[str, str]:
    machine = platform.machine().lower()
    arm = machine in ("arm64", "aarch64")
    if os.name == "nt":
        arch = "aarch64" if arm else "x86_64"
        return f"uv-{arch}-pc-windows-msvc.zip", "uv.exe"
    if sys.platform == "darwin":
        arch = "aarch64" if arm else "x86_64"
        return f"uv-{arch}-apple-darwin.tar.gz", "uv"
    arch = "aarch64" if arm else "x86_64"
    return f"uv-{arch}-unknown-linux-gnu.tar.gz", "uv"


def _extract_uv(archive: Path, target: Path, binary_name: str) -> None:
    """Extract just the uv executable from a release archive, safely."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    found = False
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if info.is_dir() or Path(info.filename).name != binary_name:
                    continue
                with zf.open(info) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                found = True
                break
    else:
        with tarfile.open(archive, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or Path(member.name).name != binary_name:
                    continue
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                found = True
                break
    if not found:
        tmp.unlink(missing_ok=True)
        raise SetupError(f"{binary_name} was not found inside {archive.name}")
    os.chmod(tmp, 0o755)
    os.replace(tmp, target)


def ensure_uv(install_dir: Path | str, progress: ProgressFn | None = None,
              log: LogFn | None = None, cancel: CancelFn | None = None) -> Path:
    """Make sure a working uv binary is available inside install_dir."""
    install_dir = Path(install_dir)
    uv = uv_binary(install_dir)
    if uv.is_file():
        result = _run_capture([str(uv), "--version"], timeout=20)
        if result.returncode == 0:
            _log(log, result.stdout.strip())
            return uv
    _say(progress, 3, "Downloading installer helper (uv)…")
    name, binary = _uv_archive_info()
    downloads = install_dir / "cache" / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    archive = downloads / name
    if archive.is_file():
        try:
            _extract_uv(archive, uv, binary)
        except (SetupError, zipfile.BadZipFile, tarfile.TarError, EOFError, OSError):
            archive.unlink(missing_ok=True)
    if not uv.is_file():
        url = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/{name}"

        def on_bytes(got: int, total: int) -> None:
            fraction = min(1.0, got / total) if total else 0.0
            _say(progress, 3 + int(5 * fraction), "Downloading installer helper (uv)…")

        net.download([url], archive, progress=on_bytes, cancel=cancel, timeout=60)
        _extract_uv(archive, uv, binary)
    result = _run_capture([str(uv), "--version"], timeout=20)
    if result.returncode != 0:
        raise SetupError("The installer helper could not start on this computer.")
    _log(log, result.stdout.strip())
    _say(progress, 8, "Installer helper ready")
    return uv


def _uv_env(install_dir: Path) -> dict[str, str]:
    return _clean_env({
        "UV_PYTHON_INSTALL_DIR": str(install_dir / "python"),
        "UV_CACHE_DIR": str(install_dir / "cache" / "uv"),
        "UV_TOOL_DIR": str(install_dir / "tools"),
        "UV_LINK_MODE": "copy",
        "UV_NO_PROGRESS": "1",
        "UV_PYTHON_DOWNLOADS": "automatic",
        "UV_PYTHON_PREFERENCE": "only-managed",
        "UV_NO_CONFIG": "1",
    })


def _venv_python_ready(python: Path) -> bool:
    if not python.is_file():
        return False
    try:
        result = _run_capture([str(python), "-c",
                               "import sys; print('%d.%d' % sys.version_info[:2])"], timeout=20)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and result.stdout.strip() == PYTHON_VERSION


def install_python(uv: Path, install_dir: Path, progress: ProgressFn | None,
                   log: LogFn | None, cancel: CancelFn | None) -> None:
    """Install the managed Python 3.12 runtime into install_dir/python."""
    _say(progress, 10, "Downloading Python 3.12 runtime…")
    _run_stream([str(uv), "python", "install", PYTHON_VERSION],
                _uv_env(install_dir), log, cancel)
    _say(progress, 20, "Python runtime ready")


def create_venv(uv: Path, install_dir: Path, venv_dir: Path, progress: ProgressFn | None,
                log: LogFn | None, cancel: CancelFn | None, force: bool = False) -> Path:
    """Create the isolated app virtual environment and return its interpreter."""
    python = paths.venv_python({"install_dir": str(install_dir)}, None)
    if force or not _venv_python_ready(python):
        _say(progress, 22, "Creating isolated app runtime…")
        _run_stream([str(uv), "venv", "--python", PYTHON_VERSION,
                     "--python-preference", "only-managed", "--clear", str(venv_dir)],
                    _uv_env(install_dir), log, cancel)
    if not _venv_python_ready(python):
        raise SetupError("The isolated Python runtime could not be created.")
    _say(progress, 24, "App runtime ready")
    return python


def _bundle_roots() -> list[Path]:
    roots: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            roots.append(Path(meipass))
        roots.append(Path(sys.executable).resolve().parent)
    here = Path(__file__).resolve().parent
    roots.append(here)
    roots.append(here.parents[1])
    return roots


def find_app_source() -> Path:
    """Return the bundled wheel if present, otherwise the source tree (dev mode)."""
    for root in _bundle_roots():
        for folder in (root / "wheels", root / "wheelhouse"):
            if folder.is_dir():
                wheels = sorted(folder.glob("camera_restore-*.whl"))
                if wheels:
                    return wheels[-1]
    here = Path(__file__).resolve().parent
    source = here.parents[1]
    if (source / "pyproject.toml").is_file():
        return source
    raise SetupError("The Camera Restore app package is missing from this installer.")


def resource_file(name: str) -> Path | None:
    """Locate a bundled installer resource such as AppIcon.icns."""
    for root in _bundle_roots():
        for candidate in (root / "resources" / name, root / "installer" / name):
            if candidate.is_file():
                return candidate
    return None


def install_torch(uv: Path, python: Path, install_dir: Path, progress: ProgressFn | None,
                  log: LogFn | None, cancel: CancelFn | None) -> str:
    """Install PyTorch, choosing the CUDA wheel on Windows NVIDIA machines."""
    summary = hardware.system_summary()
    torch_index = summary.get("torch_index") or ""
    spec = "torch==2.6.0"
    if torch_index:
        tag = torch_index.rstrip("/").rsplit("/", 1)[-1]
        if tag.startswith("cu"):
            spec = f"torch==2.6.0+{tag}"
        _say(progress, 26, "Downloading NVIDIA AI runtime (PyTorch CUDA)…")
        cmd = [str(uv), "pip", "install", "--python", str(python),
               "--index-url", torch_index, spec]
        try:
            _run_stream(cmd, _uv_env(install_dir), log, cancel)
            _say(progress, 44, "NVIDIA AI runtime ready")
            return spec
        except SetupError as exc:
            _log(log, f"CUDA PyTorch install failed ({exc}); falling back to the standard build.")
            spec = "torch==2.6.0"
    _say(progress, 30, "Downloading AI runtime (PyTorch)…")
    _run_stream([str(uv), "pip", "install", "--python", str(python), spec],
                _uv_env(install_dir), log, cancel)
    _say(progress, 44, "AI runtime ready")
    return spec


def install_app(uv: Path, python: Path, install_dir: Path, progress: ProgressFn | None,
                log: LogFn | None, cancel: CancelFn | None) -> None:
    """Install the Camera Restore package into the runtime venv."""
    source = find_app_source()
    _say(progress, 46, "Installing Camera Restore app…")
    _run_stream([str(uv), "pip", "install", "--python", str(python),
                 "--reinstall-package", "camera-restore", str(source)],
                _uv_env(install_dir), log, cancel)
    _say(progress, 56, "App installed")


def verify_runtime(python: Path, progress: ProgressFn | None, log: LogFn | None) -> dict:
    """Import the full runtime and report what will be used for restoring."""
    _say(progress, 58, "Checking the installed AI runtime…")
    code = (
        "import sys\n"
        "import torch, diffusers, cv2, PIL, camera_restore, safetensors, tkinter\n"
        "print('camera-restore', camera_restore.__version__)\n"
        "print('python', sys.version.split()[0])\n"
        "print('torch', torch.__version__)\n"
        "cuda = bool(torch.cuda.is_available())\n"
        "mps = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())\n"
        "print('cuda', cuda)\n"
        "print('mps', mps)\n"
        "print('device', torch.cuda.get_device_name(0) if cuda else ('Apple GPU (MPS)' if mps else 'CPU'))\n"
        "print('tk', tkinter.TkVersion)\n"
    )
    try:
        result = _run_capture([str(python), "-c", code], env=_clean_env(), timeout=240)
    except (OSError, subprocess.SubprocessError) as exc:
        raise SetupError(f"The installed runtime could not be checked: {exc}") from exc
    lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    if result.returncode != 0:
        detail = "\n".join(lines[-4:]) or (result.stderr or "").strip()[-800:]
        raise SetupError("The installed runtime failed its self-check:\n" + detail)
    info: dict[str, str] = {}
    for line in lines:
        _log(log, line)
        key, _, value = line.partition(" ")
        if key in ("camera-restore", "python", "torch", "cuda", "mps", "device", "tk"):
            info[key] = value.strip()
    _say(progress, 62, "AI runtime verified")
    return info


def _sh_quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def _mac_apps_dir() -> Path:
    override = os.environ.get("CAMERA_RESTORE_APPS_DIR")
    if override:
        return Path(override).expanduser()
    applications = Path("/Applications")
    if os.access(str(applications), os.W_OK):
        return applications
    return Path.home() / "Applications"


def create_mac_launcher(cfg: dict[str, str], home: Path, log: LogFn | None = None) -> Path:
    """Create (or refresh) Camera Restore.app in Applications."""
    app = _mac_apps_dir() / "Camera Restore.app"
    contents = app / "Contents"
    macos = contents / "MacOS"
    resources = contents / "Resources"
    macos.mkdir(parents=True, exist_ok=True)
    resources.mkdir(parents=True, exist_ok=True)
    venv_python = paths.venv_python(cfg, home)
    install_dir = Path(cfg["install_dir"])
    log_file = home / "logs" / "gui.log"
    info = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Camera Restore</string>
  <key>CFBundleDisplayName</key><string>Camera Restore</string>
  <key>CFBundleIdentifier</key><string>com.1khan9.camera-restore</string>
  <key>CFBundleExecutable</key><string>CameraRestore</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>{__version__}</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>CFBundleIconFile</key><string>AppIcon</string>
</dict>
</plist>
"""
    (contents / "Info.plist").write_text(info, encoding="utf-8")
    (contents / "PkgInfo").write_text("APPL????", encoding="ascii")
    icon = resource_file("AppIcon.icns")
    if icon is not None:
        shutil.copyfile(icon, resources / "AppIcon.icns")
    script = (
        "#!/bin/sh\n"
        f"export CAMERA_RESTORE_HOME={_sh_quote(str(home))}\n"
        f"cd {_sh_quote(str(install_dir))} 2>/dev/null || true\n"
        f"mkdir -p {_sh_quote(str(log_file.parent))} 2>/dev/null || true\n"
        f"exec {_sh_quote(str(venv_python))} -m camera_restore.app \"$@\" >> {_sh_quote(str(log_file))} 2>&1\n"
    )
    launcher = macos / "CameraRestore"
    launcher.write_text(script, encoding="utf-8")
    os.chmod(launcher, 0o755)
    _log(log, f"Installed Camera Restore.app in {app.parent}")
    return app


def create_windows_launcher(cfg: dict[str, str], home: Path,
                            log: LogFn | None = None) -> Path | None:
    """Copy the launcher executable and create Desktop and Start Menu shortcuts."""
    install_dir = Path(cfg["install_dir"])
    if not getattr(sys, "frozen", False):
        _log(log, "Running from source: skipping Windows shortcuts.")
        return None
    source = Path(sys.executable)
    target = install_dir / "Camera Restore.exe"
    if source.resolve() != target.resolve():
        try:
            shutil.copy2(source, target)
        except OSError as exc:
            _log(log, f"Could not copy the launcher executable: {exc}")
            return None
    ps = shutil.which("powershell") or shutil.which("powershell.exe") or "powershell.exe"
    script_path = install_dir / "cache" / "make-shortcuts.ps1"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "$ws = New-Object -ComObject WScript.Shell\n"
        "$target = $env:CR_TARGET\n"
        "$workdir = $env:CR_WORKDIR\n"
        "foreach ($dir in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {\n"
        "  if ($dir -and (Test-Path -LiteralPath $dir)) {\n"
        "    $s = $ws.CreateShortcut((Join-Path $dir 'Camera Restore.lnk'))\n"
        "    $s.TargetPath = $target\n"
        "    $s.WorkingDirectory = $workdir\n"
        "    $s.IconLocation = \"$target,0\"\n"
        "    $s.Description = 'Camera Restore'\n"
        "    $s.Save()\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["CR_TARGET"] = str(target)
    env["CR_WORKDIR"] = str(install_dir)
    try:
        result = subprocess.run([
            ps, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-WindowStyle", "Hidden", "-File", str(script_path),
        ], env=env, capture_output=True, text=True, timeout=60, creationflags=CREATE_NO_WINDOW,
            stdin=subprocess.DEVNULL)
        if result.returncode != 0:
            _log(log, f"Shortcut creation warning: {(result.stderr or result.stdout).strip()}")
        else:
            _log(log, "Created Desktop and Start Menu shortcuts.")
    except (OSError, subprocess.SubprocessError) as exc:
        _log(log, f"Shortcut creation warning: {exc}")
    return target


def create_launchers(cfg: dict[str, str], home: Path, log: LogFn | None = None) -> str | None:
    """Create platform launchers for the installed app."""
    if sys.platform == "darwin":
        return str(create_mac_launcher(cfg, home, log))
    if os.name == "nt":
        target = create_windows_launcher(cfg, home, log)
        return str(target) if target is not None else None
    return None


def normalize_config(cfg: dict[str, str], home: Path | None = None) -> dict[str, str]:
    """Expand user paths and fill defaults; does not create anything."""
    base = home or paths.default_home()
    defaults = paths.default_config(base)
    result = dict(defaults)
    for key in defaults:
        value = cfg.get(key)
        if isinstance(value, str) and value.strip():
            result[key] = str(Path(value.strip()).expanduser().absolute())
    return result


def run_setup(cfg: dict[str, str], home: Path | None = None,
              progress: ProgressFn | None = None, log: LogFn | None = None,
              cancel: CancelFn | None = None, force_reinstall: bool = False) -> dict:
    """Perform the complete installation into cfg['install_dir'] / models_dir.

    Safe to re-run: existing runtime pieces and verified models are reused.
    """
    base_home = Path(home) if home is not None else paths.default_home()
    cfg = normalize_config(cfg, base_home)
    install_dir = Path(cfg["install_dir"])
    models_dir = Path(cfg["models_dir"])
    output_dir = Path(cfg["output_dir"])
    _say(progress, 1, "Preparing folders…")
    for folder in (install_dir, models_dir, output_dir, install_dir / "logs", base_home):
        folder.mkdir(parents=True, exist_ok=True)
    free = hardware.disk_free_gb(install_dir)
    if free and free < 2.0:
        raise SetupError(f"Not enough free disk space in {install_dir} "
                         f"({free:.1f} GB free; at least 2 GB is needed).")
    paths.save_config(cfg, base_home)
    uv = ensure_uv(install_dir, progress, log, cancel)
    install_python(uv, install_dir, progress, log, cancel)
    venv = paths.venv_dir(cfg, base_home)
    python = create_venv(uv, install_dir, venv, progress, log, cancel, force=force_reinstall)
    torch_spec = install_torch(uv, python, install_dir, progress, log, cancel)
    install_app(uv, python, install_dir, progress, log, cancel)
    runtime = verify_runtime(python, progress, log)
    runtime["torch_spec"] = torch_spec

    def on_models(fraction: float, message: str) -> None:
        _say(progress, 62 + int(35 * max(0.0, min(1.0, fraction))),
             message.replace(" — ", " · "))

    models_result = models.ensure_models(models_dir, progress=on_models, cancel=cancel)
    _say(progress, 98, "Creating app shortcuts…")
    launcher = create_launchers(cfg, base_home, log)
    paths.mark_setup_complete(cfg, base_home)
    _say(progress, 100, "Camera Restore is ready")
    return {
        "config": cfg,
        "runtime": runtime,
        "models": models_result,
        "launcher": launcher,
        "home": str(base_home),
    }


def launch_app(cfg: dict[str, str] | None = None, home: Path | None = None) -> None:
    """Start the installed Camera Restore GUI in the background."""
    base = home or paths.default_home()
    cfg = paths.load_config(base) if cfg is None else cfg
    if sys.platform == "darwin":
        app = _mac_apps_dir() / "Camera Restore.app"
        if app.is_dir():
            subprocess.Popen(["open", str(app)], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
    python = paths.venv_python(cfg, base)
    if not python.is_file():
        raise SetupError("Camera Restore is not installed yet. Run setup first.")
    windowed = python.with_name("pythonw.exe") if os.name == "nt" else python
    env = _clean_env({"CAMERA_RESTORE_HOME": str(base)})
    subprocess.Popen([str(windowed), "-m", "camera_restore.app"], cwd=cfg["install_dir"],
                     env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW,
                     start_new_session=(os.name != "nt"))


def _emit(line: str, error: bool = False) -> None:
    stream = sys.stderr if error else sys.stdout
    if stream is not None:
        print(line, file=stream, flush=True)


def headless_main(argv: list[str] | None = None) -> int:
    """Command-line installer used for automation and tests."""
    parser = argparse.ArgumentParser(prog="camera-restore-setup",
                                     description="Install Camera Restore without a window")
    parser.add_argument("--install-dir")
    parser.add_argument("--models-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--force", action="store_true", help="recreate the runtime venv")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    base = paths.default_home()
    cfg = paths.load_config(base)
    if args.install_dir:
        cfg["install_dir"] = args.install_dir
    if args.models_dir:
        cfg["models_dir"] = args.models_dir
    if args.output_dir:
        cfg["output_dir"] = args.output_dir

    def on_progress(percent: int, message: str) -> None:
        if not args.quiet:
            _emit(f"[{percent:3d}%] {message}")

    def on_log(line: str) -> None:
        if not args.quiet:
            _emit(f"    {line}")

    try:
        result = run_setup(cfg, base, progress=on_progress, log=on_log,
                           force_reinstall=args.force)
    except SetupCancelled:
        _emit("Setup cancelled.", error=True)
        return 130
    except SetupError as exc:
        _emit(f"Setup failed: {exc}", error=True)
        return 1
    if not args.quiet:
        _emit(f"Installed in {result['config']['install_dir']}")
        _emit(f"Models in {result['config']['models_dir']}")
        _emit(f"Photos will be saved in {result['config']['output_dir']}")
        if result.get("launcher"):
            _emit(f"Launcher: {result['launcher']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(headless_main())
