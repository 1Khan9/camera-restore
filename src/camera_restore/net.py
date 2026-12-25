"""Resumable HTTP downloads with retries, atomic writes and hash verification."""

from __future__ import annotations

import hashlib
import http.client
import logging
import os
import random
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

try:  # a bundled CA file keeps HTTPS working inside frozen installers
    import certifi

    SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except (ImportError, OSError, ssl.SSLError):
    SSL_CONTEXT = None

LOGGER = logging.getLogger("camera_restore.net")
USER_AGENT = "CameraRestore/1.0 (+https://github.com/1Khan9/camera-restore)"
CHUNK_BYTES = 256 * 1024
TRANSIENT_STATUS = {408, 425, 429, 500, 502, 503, 504}
MAX_TRIES = 5
HASH_ATTEMPTS = 2

ProgressFn = Callable[[int, int], None]
CancelFn = Callable[[], bool]


class DownloadError(RuntimeError):
    """Raised when every URL failed or verification did not pass."""


class DownloadCancelled(RuntimeError):
    """Raised when the caller's cancel callback returns True."""


def _sleep(seconds: float, cancel: CancelFn | None) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cancel is not None and cancel():
            raise DownloadCancelled("download cancelled")
        time.sleep(min(0.25, max(0.0, end - time.monotonic())))


def _backoff(attempt: int, base: float) -> float:
    delay = min(60.0, base * (2 ** (attempt - 1)))
    return delay * (0.75 + random.random() * 0.5)


def sha256_file(path: Path, cancel: CancelFn | None = None) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            if cancel is not None and cancel():
                raise DownloadCancelled("cancelled while hashing")
            digest.update(chunk)
    return digest.hexdigest()


def _download_once(url: str, part: Path, total_hint: int | None, progress: ProgressFn | None,
                   cancel: CancelFn | None, timeout: float) -> int:
    """Download or resume one URL into part; return the final byte size."""
    existing = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    last_report = 0.0
    open_kwargs = {"timeout": timeout}
    if SSL_CONTEXT is not None and url.lower().startswith("https://"):
        open_kwargs["context"] = SSL_CONTEXT
    with urllib.request.urlopen(request, **open_kwargs) as response:
        status = getattr(response, "status", 200)
        if existing > 0 and status == 206:
            mode = "ab"
        else:
            mode = "wb"
            existing = 0
        length = response.headers.get("Content-Length")
        expected = existing + int(length) if length and length.isdigit() else (total_hint or 0)
        with part.open(mode) as handle:
            while True:
                if cancel is not None and cancel():
                    raise DownloadCancelled("download cancelled")
                chunk = response.read(CHUNK_BYTES)
                if not chunk:
                    break
                handle.write(chunk)
                existing += len(chunk)
                now = time.monotonic()
                if progress is not None and (now - last_report >= 0.1 or existing == expected):
                    progress(existing, expected)
                    last_report = now
    if progress is not None:
        progress(existing, expected or existing)
    return existing


def _fetch_url(url: str, part: Path, *, sha256: str | None, size: int | None,
               progress: ProgressFn | None, cancel: CancelFn | None,
               retries: int, timeout: float, backoff_base: float) -> None:
    """Try one URL up to retries times, then verify and atomically move it into place."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        if cancel is not None and cancel():
            raise DownloadCancelled("download cancelled")
        try:
            actual = _download_once(url, part, size, progress, cancel, timeout)
            if size is not None and actual != size:
                part.unlink(missing_ok=True)
                raise DownloadError(f"size mismatch: got {actual}, expected {size}")
            if sha256 is not None:
                if part.stat().st_size != size if size is not None else False:
                    raise DownloadError("downloaded size changed while verifying")
                digest = sha256_file(part, cancel)
                if digest != sha256:
                    part.unlink(missing_ok=True)
                    raise DownloadError(f"sha256 mismatch: got {digest}, expected {sha256}")
            return
        except DownloadCancelled:
            raise
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in TRANSIENT_STATUS:
                raise DownloadError(f"HTTP {exc.code} from {url}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException,
                DownloadError) as exc:
            last_error = exc
        if attempt < retries:
            _sleep(_backoff(attempt, backoff_base), cancel)
    raise DownloadError(f"failed after {retries} tries: {url}: {last_error}")


def download(urls: str | Sequence[str], dest: Path, *, sha256: str | None = None,
             size: int | None = None, progress: ProgressFn | None = None,
             cancel: CancelFn | None = None, retries: int = MAX_TRIES,
             timeout: float = 30.0, backoff_base: float = 1.0) -> Path:
    """Download the first working URL to dest, resuming and verifying when possible.

    creates dest.parent if needed, writes into dest.part and only renames after
    size/hash verification. Tries up to HASH_ATTEMPTS fresh downloads on hash mismatch.
    """
    url_list = [urls] if isinstance(urls, str) else list(urls)
    if not url_list:
        raise DownloadError("no URL given")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    errors: list[str] = []
    for hash_attempt in range(HASH_ATTEMPTS):
        for url in url_list:
            try:
                _fetch_url(url, part, sha256=sha256, size=size, progress=progress,
                           cancel=cancel, retries=retries, timeout=timeout,
                           backoff_base=backoff_base)
                os.replace(part, dest)
                return dest
            except DownloadCancelled:
                raise
            except DownloadError as exc:
                errors.append(f"{url}: {exc}")
                LOGGER.warning("download attempt failed (%s): %s", url, exc)
        if sha256 is None:
            break
    part.unlink(missing_ok=True)
    raise DownloadError("all download attempts failed: " + " | ".join(errors[-4:]))
