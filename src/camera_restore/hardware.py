"""Detect available compute devices and choose safe tile sizes."""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

MIB = 1024 ** 3
CUDA_TILE_TABLE = ((5.3, 768), (4.2, 512), (3.2, 384), (2.4, 256), (1.9, 192))
MPS_TILE_TABLE = ((5.3, 768), (4.2, 512), (3.2, 384), (2.4, 256), (1.9, 192))
CPU_TILE = 384
MIN_CUDA_FREE_GB = 1.4


class HardwareError(RuntimeError):
    """Raised when a requested device is not available."""


@dataclass(frozen=True)
class DeviceInfo:
    """The chosen compute device and tile configuration."""

    kind: str
    name: str
    index: int | None
    total_memory_gb: float | None
    free_memory_gb: float | None
    tile: int
    dtype_name: str

    def torch_device(self) -> str:
        """Return the string accepted by torch.device()."""
        if self.kind == "cuda":
            return f"cuda:{self.index if self.index is not None else 0}"
        return self.kind

    def describe(self) -> str:
        """Return a short human-readable description for the UI."""
        if self.kind == "cuda":
            memory = f" ({self.total_memory_gb:.1f} GB)" if self.total_memory_gb else ""
            return f"{self.name}{memory} · CUDA {self.dtype_name} · {self.tile} px tiles"
        if self.kind == "mps":
            memory = f" · {self.total_memory_gb:.0f} GB RAM" if self.total_memory_gb else ""
            return f"{self.name}{memory} · Metal/MPS {self.dtype_name} · {self.tile} px tiles"
        return f"{self.name} · CPU {self.dtype_name} · {self.tile} px tiles"


def total_ram_gb() -> float:
    """Return the machine's physical RAM in GiB."""
    if os.name == "nt":
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        try:
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullTotalPhys / 2**30
        except (OSError, AttributeError):
            return 0.0
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True,
                                 text=True, timeout=5, check=True)
            return int(out.stdout.strip()) / 2**30
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024 / 2**30
    except (OSError, ValueError, IndexError):
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return 0.0


def cpu_name() -> str:
    """Return a short processor description."""
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, timeout=5, check=True)
            if out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    if os.name == "nt":
        try:
            name = platform.processor().strip()
            if name:
                return name
        except OSError:
            pass
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.machine() or "CPU"


def _tile_for(free_gb: float, table: tuple[tuple[float, int], ...]) -> int:
    for minimum, tile in table:
        if free_gb >= minimum:
            return tile
    return 128


def _cuda_devices(torch) -> list[DeviceInfo]:
    devices: list[DeviceInfo] = []
    try:
        count = torch.cuda.device_count()
    except (AttributeError, RuntimeError):
        return devices
    bf16 = False
    try:
        bf16 = bool(torch.cuda.is_bf16_supported())
    except (AttributeError, RuntimeError):
        bf16 = False
    dtype_name = "bfloat16" if bf16 else "float16"
    for index in range(count):
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            name = torch.cuda.get_device_name(index)
        except (RuntimeError, OSError):
            continue
        free_gb = free_bytes / MIB
        if free_gb < MIN_CUDA_FREE_GB:
            continue
        devices.append(DeviceInfo("cuda", name, index, total_bytes / MIB, free_gb,
                                  _tile_for(free_gb, CUDA_TILE_TABLE), dtype_name))
    devices.sort(key=lambda item: (item.free_memory_gb or 0.0, item.total_memory_gb or 0.0),
                 reverse=True)
    return devices


def _mps_device(torch) -> DeviceInfo | None:
    try:
        backends = torch.backends
        if not (backends.mps.is_built() and backends.mps.is_available()):
            return None
    except (AttributeError, RuntimeError):
        return None
    ram = total_ram_gb()
    free_gb = max(1.0, ram * 0.65)
    try:
        recommended = torch.mps.recommended_max_memory()
        current = torch.mps.current_allocated_memory()
        if recommended and recommended > 0:
            free_gb = max(0.5, (recommended - current) / MIB)
    except (AttributeError, RuntimeError):
        pass
    chip = cpu_name()
    name = f"{chip} GPU" if chip.startswith("Apple") else "Apple GPU"
    return DeviceInfo("mps", name, None, ram or None, free_gb,
                      _tile_for(free_gb, MPS_TILE_TABLE), "float16")


def _cpu_device() -> DeviceInfo:
    ram = total_ram_gb()
    return DeviceInfo("cpu", cpu_name(), None, ram or None, None, CPU_TILE, "float32")


def select_device(torch_module=None, preference: str = "auto") -> DeviceInfo:
    """Choose the best available device according to preference.

    preference: auto (CUDA, then MPS, then CPU), cuda, mps, or cpu.
    Raises HardwareError when an explicitly requested backend is unavailable.
    """
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError as exc:
            raise HardwareError("PyTorch is not installed yet; run Camera Restore Setup") from exc
    choice = (preference or "auto").lower()
    if choice == "cpu":
        return _cpu_device()
    cuda = _cuda_devices(torch_module) if choice in ("auto", "cuda") else []
    mps = _mps_device(torch_module) if choice in ("auto", "mps") and not cuda else None
    if choice == "cuda":
        if not cuda:
            raise HardwareError("No usable NVIDIA CUDA GPU found with enough free VRAM")
        return cuda[0]
    if choice == "mps":
        mps = _mps_device(torch_module)
        if mps is None:
            raise HardwareError("Apple Metal (MPS) is not available on this machine")
        return mps
    if choice != "auto":
        raise HardwareError(f"Unknown device choice: {preference}")
    if cuda:
        return cuda[0]
    if mps is not None:
        return mps
    return _cpu_device()


def torch_dtype(torch, dtype_name: str):
    """Resolve a dtype name such as bfloat16, float16 or float32."""
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype_name]


def python_minor_version() -> str:
    """Return the running interpreter's major.minor version."""
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def default_download_estimate_gb(platform_name: str | None = None) -> float:
    """Rough download size for the Python packages and models."""
    name = platform_name or ("macos" if sys.platform == "darwin" else "windows")
    packages = 0.8 if name == "macos" else 2.8
    return round(packages + 1.8, 1)
