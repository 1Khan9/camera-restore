"""Download and verify the PiSA-SR models and support assets."""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import net

LOGGER = logging.getLogger("camera_restore.models")
ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
MODEL_RELEASE = "https://github.com/1Khan9/camera-restore/releases/download/models-v1"
UNET_URLS = (
    "https://huggingface.co/ndtran0101/pisa-sr-diffusers/resolve/main/"
    "unet_full/diffusion_pytorch_model.safetensors",
    "https://hf-mirror.com/ndtran0101/pisa-sr-diffusers/resolve/main/"
    "unet_full/diffusion_pytorch_model.safetensors",
)
VAE_URLS = (f"{MODEL_RELEASE}/vae_fp16.safetensors",)


@dataclass(frozen=True)
class ModelFile:
    """One file the engine needs, either copied from assets or downloaded."""

    name: str
    size: int
    sha256: str
    urls: tuple[str, ...] = ()
    asset: str | None = None


MODEL_FILES: tuple[ModelFile, ...] = (
    ModelFile("empty_prompt_embed.safetensors", 157792,
              "168af1d1d833d2a1ed41e94ae6f4bcff7edf0773396ba219f67d0dc8f60f8158",
              asset="empty_prompt_embed.safetensors"),
    ModelFile("face_detection_yunet_2023mar.onnx", 232589,
              "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
              asset="face_detection_yunet_2023mar.onnx"),
    ModelFile("unet_full/config.json", 1875,
              "ea746caa4639b8e3fccf10445b72c27fedc0eb3eac91ddd64e1ee57abce37a65",
              asset="unet_full/config.json"),
    ModelFile("vae/config.json", 553,
              "424117cb534ce03497c41305ed868980123917b2b6abba4bbaa615e968772903",
              asset="vae/config.json"),
    ModelFile("unet_full/diffusion_pytorch_model.safetensors", 1731904736,
              "06dd0ce5e7eb5882fe5f85f5862b47f8b60030b982009481e4b88efc0d6cd381",
              urls=UNET_URLS),
    ModelFile("vae/diffusion_pytorch_model.fp16.safetensors", 167335342,
              "3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a",
              urls=VAE_URLS),
)

DOWNLOAD_BYTES = sum(item.size for item in MODEL_FILES if item.urls)
TOTAL_BYTES = sum(item.size for item in MODEL_FILES)
STAMP_NAME = ".verified.json"


def _file_matches(path: Path, item: ModelFile) -> bool:
    try:
        return path.is_file() and path.stat().st_size == item.size
    except OSError:
        return False


def _hash_matches(path: Path, item: ModelFile, cancel: CancelFn | None = None) -> bool:
    try:
        return _file_matches(path, item) and net.sha256_file(path, cancel) == item.sha256
    except (OSError, net.DownloadCancelled):
        return False


def _read_stamp(models_dir: Path) -> dict:
    try:
        data = json.loads((models_dir / STAMP_NAME).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_stamp(models_dir: Path, item: ModelFile, path: Path) -> None:
    stamp = _read_stamp(models_dir)
    try:
        stat = path.stat()
    except OSError:
        return
    stamp[item.name] = {"sha256": item.sha256, "size": item.size, "mtime_ns": stat.st_mtime_ns}
    target = models_dir / STAMP_NAME
    tmp = target.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    except OSError as exc:
        LOGGER.warning("could not write model verification stamp: %s", exc)


def _trusted(models_dir: Path, item: ModelFile, path: Path, stamp: dict) -> bool:
    if not _file_matches(path, item):
        return False
    record = stamp.get(item.name)
    if isinstance(record, dict):
        try:
            if (record.get("sha256") == item.sha256 and record.get("size") == item.size
                    and record.get("mtime_ns") == path.stat().st_mtime_ns):
                return True
        except OSError:
            return False
    return False


def sync_bundled_assets(models_dir: Path) -> None:
    """Copy the small bundled configs and support assets into models_dir."""
    models_dir = Path(models_dir)
    for item in MODEL_FILES:
        if item.asset is None:
            continue
        dest = models_dir / item.name
        if _hash_matches(dest, item):
            continue
        source = ASSETS_DIR / item.asset
        if not source.is_file():
            raise FileNotFoundError(f"bundled model asset missing: {source}")
        if source.stat().st_size != item.size:
            raise ValueError(f"bundled asset has the wrong size: {source}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        shutil.copyfile(source, tmp)
        os.replace(tmp, dest)


def missing_models(models_dir: Path, deep: bool = False) -> list[str]:
    """Return the relative names of missing or truncated model files."""
    models_dir = Path(models_dir)
    stamp = _read_stamp(models_dir) if deep else {}
    missing: list[str] = []
    for item in MODEL_FILES:
        path = models_dir / item.name
        if item.asset is not None:
            if not _hash_matches(path, item):
                missing.append(item.name)
        elif deep:
            if not _trusted(models_dir, item, path, stamp) and not _hash_matches(path, item):
                missing.append(item.name)
        elif not _file_matches(path, item):
            missing.append(item.name)
    return missing


def models_ready(models_dir: Path) -> bool:
    """True when every required model file exists with the expected size."""
    return not missing_models(models_dir)


def _checkpoint(models_dir: Path, item: ModelFile) -> None:
    path = models_dir / item.name
    if not _hash_matches(path, item):
        raise net.DownloadError(f"verification failed for {item.name}")
    _write_stamp(models_dir, item, path)


def ensure_models(models_dir: Path, progress: ProgressFn | None = None,
                  cancel: CancelFn | None = None) -> dict:
    """Make all models available, copying small assets and downloading the rest.

    Returns a summary dict with models_dir, total_bytes and downloaded names.
    Raises net.DownloadError or net.DownloadCancelled on failure/cancel.
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    sync_bundled_assets(models_dir)
    downloads = [item for item in MODEL_FILES if item.urls]
    done = 0

    def report(fraction: float, message: str) -> None:
        if progress is not None:
            progress(max(0.0, min(1.0, fraction)), message)

    downloaded: list[str] = []
    for item in downloads:
        dest = models_dir / item.name
        if _trusted(models_dir, item, dest, _read_stamp(models_dir)):
            done += item.size
            report(done / DOWNLOAD_BYTES, f"Using {Path(item.name).name}")
            continue
        LOGGER.info("downloading %s (%d bytes)", item.name, item.size)

        def on_bytes(got: int, total: int, item: ModelFile = item, done: int = done) -> None:
            total = total or item.size
            fraction = (done + (got / max(1, total)) * item.size) / DOWNLOAD_BYTES
            report(fraction, f"Downloading {Path(item.name).name} — "
                             f"{got / 2**20:.0f} / {item.size / 2**20:.0f} MB")

        net.download(item.urls, dest, sha256=item.sha256, size=item.size,
                     progress=on_bytes, cancel=cancel)
        _checkpoint(models_dir, item)
        downloaded.append(item.name)
        done += item.size
        report(done / DOWNLOAD_BYTES, f"Downloaded {Path(item.name).name}")
    report(1.0, "Models ready")
    return {"models_dir": str(models_dir), "total_bytes": TOTAL_BYTES,
            "downloaded": downloaded}
