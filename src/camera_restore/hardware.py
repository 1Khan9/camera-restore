"""Detect available compute devices and choose safe tile sizes."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

MIB = 1024 ** 3
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
CUDA_TILE_TABLE = ((5.3, 768), (4.2, 512), (3.2, 384), (2.4, 256), (1.9, 192))
MPS_TILE_TABLE = ((5.3, 512), (3.2, 384), (2.4, 256), (1.9, 192))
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


def _hidden_run(args: list[str], timeout: float = 8.0) -> subprocess.CompletedProcess | None:
    """Run a small probe command without showing a console window on Windows."""
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                              creationflags=CREATE_NO_WINDOW)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _nvidia_smi_names() -> list[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        candidate = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        if os.name == "nt" and candidate.is_file():
            exe = str(candidate)
    if not exe:
        return []
    result = _hidden_run([exe, "--query-gpu=name", "--format=csv,noheader"], timeout=6)
    if result is None or result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def gpu_names() -> list[str]:
    """Return graphics adapter names using lightweight OS probes (no torch needed)."""
    if sys.platform == "darwin":
        chip = cpu_name()
        if platform.machine() in ("arm64", "aarch64") and chip:
            return [f"{chip} GPU"]
        return []
    if os.name == "nt":
        names: list[str] = []
        ps = shutil.which("powershell") or shutil.which("powershell.exe") or "powershell.exe"
        result = _hidden_run([
            ps, "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
        ], timeout=10)
        if result is not None and result.returncode == 0:
            names.extend(line.strip() for line in result.stdout.splitlines() if line.strip())
        for name in _nvidia_smi_names():
            if not any(name.lower() in existing.lower() or existing.lower() in name.lower()
                       for existing in names):
                names.append(name)
        return names
    return _nvidia_smi_names()


def has_nvidia_gpu() -> bool:
    """True when an NVIDIA adapter is present (CAMERA_RESTORE_CUDA=0/1 overrides)."""
    override = os.environ.get("CAMERA_RESTORE_CUDA")
    if override in ("0", "false", "no"):
        return False
    if override in ("1", "true", "yes"):
        return True
    return any("nvidia" in name.lower() for name in gpu_names())


def disk_free_gb(path: Path | str) -> float:
    """Return free disk space in GiB at path (walking up to the nearest existing parent)."""
    target = Path(path).expanduser().absolute()
    while not target.exists() and target != target.parent:
        target = target.parent
    try:
        return shutil.disk_usage(target).free / MIB
    except OSError:
        return 0.0


def system_summary() -> dict:
    """Return a plain description of this computer for the setup wizard."""
    plat = sys.platform
    label = "macOS" if plat == "darwin" else ("Windows" if os.name == "nt" else "Linux")
    apple_silicon = plat == "darwin" and platform.machine() in ("arm64", "aarch64")
    gpus = gpu_names()
    nvidia = has_nvidia_gpu() or any("nvidia" in g.lower() for g in gpus)
    if apple_silicon:
        backend = "Apple GPU (Metal / MPS)"
    elif nvidia:
        backend = f"{gpus[0] if gpus else 'NVIDIA GPU'} (CUDA)"
    elif label == "macOS":
        backend = "CPU"
    else:
        backend = "CPU (no supported NVIDIA GPU detected)"
    return {
        "platform": label,
        "machine": platform.machine(),
        "cpu": cpu_name(),
        "ram_gb": round(total_ram_gb(), 1),
        "gpus": gpus,
        "has_nvidia": nvidia,
        "apple_silicon": apple_silicon,
        "backend": backend,
        "download_estimate_gb": default_download_estimate_gb(label.lower(), nvidia),
        "torch_index": (os.environ.get("CAMERA_RESTORE_TORCH_INDEX")
                        or ("https://download.pytorch.org/whl/cu124" if nvidia and os.name == "nt" else "")),
    }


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


def default_download_estimate_gb(platform_name: str | None = None,
                                 has_nvidia: bool | None = False) -> float:
    """Rough download size for the Python packages and models."""
    name = platform_name or ("macos" if sys.platform == "darwin" else
                             ("windows" if os.name == "nt" else "linux"))
    if name == "macos":
        packages = 0.9
    elif name == "windows" and has_nvidia:
        packages = 3.1
    else:
        packages = 0.5
    return round(packages + 1.8, 1)
