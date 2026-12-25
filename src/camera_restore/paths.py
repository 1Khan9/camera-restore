"""Locate the application home, configuration and model directories."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

APP_DIR_NAME = "CameraRestore"


def default_home() -> Path:
    """Return the per-user application directory unless overridden by CAMERA_RESTORE_HOME."""
    override = os.environ.get("CAMERA_RESTORE_HOME")
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_DIR_NAME
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_DIR_NAME
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg) if xdg else Path.home() / ".local" / "share") / "camera-restore"


def default_output_dir() -> Path:
    """Return the folder where restored photos are saved by default."""
    pictures = Path.home() / "Pictures"
    if pictures.is_dir():
        return pictures / "Camera Restore"
    return Path.home() / "Camera Restore Photos"


def config_path(home: Path | None = None) -> Path:
    """Return the path of the installation config file."""
    return (home or default_home()) / "config.json"


def default_config(home: Path | None = None) -> dict[str, str]:
    """Return the built-in config for a home directory."""
    base = home or default_home()
    return {
        "install_dir": str(base),
        "models_dir": str(base / "models"),
        "output_dir": str(default_output_dir()),
    }


def load_config(home: Path | None = None) -> dict[str, str]:
    """Read config.json, filling missing keys from the defaults."""
    base = home or default_home()
    cfg = default_config(base)
    try:
        data = json.loads(config_path(base).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return cfg
    if isinstance(data, dict):
        for key in cfg:
            value = data.get(key)
            if isinstance(value, str) and value:
                cfg[key] = str(Path(value).expanduser()) if key != "install_dir" else value
    return cfg


def save_config(cfg: dict[str, str], home: Path | None = None) -> Path:
    """Atomically write config.json and return its path."""
    path = config_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def models_dir(home: Path | None = None) -> Path:
    """Return the active models directory."""
    override = os.environ.get("CAMERA_RESTORE_MODELS")
    if override:
        return Path(override).expanduser()
    return Path(load_config(home)["models_dir"])


def venv_dir(cfg: dict[str, str] | None = None, home: Path | None = None) -> Path:
    """Return the runtime virtual environment directory."""
    cfg = cfg or load_config(home)
    return Path(cfg["install_dir"]) / "venv"


def venv_python(cfg: dict[str, str] | None = None, home: Path | None = None,
                windowed: bool = False) -> Path:
    """Return the runtime interpreter path inside the virtual environment."""
    vd = venv_dir(cfg, home)
    if os.name == "nt":
        return vd / "Scripts" / ("pythonw.exe" if windowed else "python.exe")
    return vd / "bin" / "python"


def setup_marker(home: Path | None = None) -> Path:
    """Return the file written once setup finishes."""
    return (home or default_home()) / "setup-complete.json"


def is_setup_complete(cfg: dict[str, str] | None = None, home: Path | None = None,
                      check_models: bool = True) -> bool:
    """True when the runtime, config and models are all in place."""
    base = home or default_home()
    cfg = cfg or load_config(base)
    if not setup_marker(base).is_file():
        return False
    try:
        if not venv_python(cfg, base).is_file():
            return False
    except OSError:
        return False
    if check_models:
        from . import models

        return models.models_ready(Path(cfg["models_dir"]))
    return True


def mark_setup_complete(cfg: dict[str, str], home: Path | None = None) -> Path:
    """Record a completed setup next to config.json."""
    from . import __version__

    marker = setup_marker(home)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"version": __version__, "config": cfg}, indent=2) + "\n",
                      encoding="utf-8")
    return marker
