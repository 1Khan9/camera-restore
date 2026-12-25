"""Hardware selection tests using fake torch modules (no GPU needed)."""

import unittest

from camera_restore import hardware
from camera_restore.hardware import DeviceInfo, HardwareError


class FakeMPSBackend:
    def __init__(self, available=True, built=True):
        self._available = available
        self._built = built

    def is_available(self):
        return self._available

    def is_built(self):
        return self._built


class FakeBackends:
    def __init__(self, mps_available=True):
        self.mps = FakeMPSBackend(mps_available)


class FakeCuda:
    def __init__(self, devices, bf16=True):
        self.devices = devices
        self.bf16 = bf16

    def device_count(self):
        return len(self.devices)

    def mem_get_info(self, index):
        return self.devices[index]["free"], self.devices[index]["total"]

    def get_device_name(self, index):
        return self.devices[index]["name"]

    def is_bf16_supported(self):
        return self.bf16


class FakeTorch:
    def __init__(self, cuda_devices=None, mps_available=False, bf16=True):
        self.cuda = FakeCuda(cuda_devices or [], bf16=bf16)
        self.backends = FakeBackends(mps_available)

    bfloat16 = "bf16"
    float16 = "fp16"
    float32 = "fp32"


GIB = 1024 ** 3


def cuda_device(name="NVIDIA GeForce RTX 4070", free_gb=8.0, total_gb=12.0):
    return {"name": name, "free": int(free_gb * GIB), "total": int(total_gb * GIB)}


class TileTests(unittest.TestCase):
    def test_tile_table_thresholds(self):
        self.assertEqual(hardware._tile_for(9.0, hardware.CUDA_TILE_TABLE), 768)
        self.assertEqual(hardware._tile_for(5.3, hardware.CUDA_TILE_TABLE), 768)
        self.assertEqual(hardware._tile_for(5.29, hardware.CUDA_TILE_TABLE), 512)
        self.assertEqual(hardware._tile_for(4.2, hardware.CUDA_TILE_TABLE), 512)
        self.assertEqual(hardware._tile_for(3.5, hardware.CUDA_TILE_TABLE), 384)
        self.assertEqual(hardware._tile_for(1.5, hardware.CUDA_TILE_TABLE), 128)
        self.assertEqual(hardware._tile_for(9.0, hardware.MPS_TILE_TABLE), 512)


class SelectionTests(unittest.TestCase):
    def test_auto_prefers_cuda_over_mps(self):
        torch = FakeTorch([cuda_device()], mps_available=True)
        dev = hardware.select_device(torch, "auto")
        self.assertEqual(dev.kind, "cuda")
        self.assertEqual(dev.torch_device(), "cuda:0")
        self.assertEqual(dev.tile, 768)
        self.assertEqual(dev.dtype_name, "bfloat16")
        self.assertIn("CUDA", dev.describe())

    def test_cuda_without_bf16_uses_fp16(self):
        torch = FakeTorch([cuda_device(free_gb=4.5)], bf16=False)
        dev = hardware.select_device(torch, "cuda")
        self.assertEqual(dev.dtype_name, "float16")
        self.assertEqual(dev.tile, 512)

    def test_cuda_picks_device_with_most_free_memory(self):
        torch = FakeTorch([cuda_device("small", 2.5, 4.0), cuda_device("big", 9.0, 12.0)])
        dev = hardware.select_device(torch, "auto")
        self.assertEqual(dev.name, "big")
        self.assertEqual(dev.index, 1)
        self.assertEqual(dev.torch_device(), "cuda:1")

    def test_low_vram_cuda_is_skipped(self):
        torch = FakeTorch([cuda_device(free_gb=0.5, total_gb=2.0)], mps_available=False)
        dev = hardware.select_device(torch, "auto")
        self.assertEqual(dev.kind, "cpu")
        self.assertEqual(dev.dtype_name, "float32")
        with self.assertRaises(HardwareError):
            hardware.select_device(torch, "cuda")

    def test_mps_selected_on_apple_silicon(self):
        torch = FakeTorch(mps_available=True)

        class FakeMPS:
            @staticmethod
            def recommended_max_memory():
                return 8 * GIB

            @staticmethod
            def current_allocated_memory():
                return 1 * GIB

        torch.mps = FakeMPS
        dev = hardware.select_device(torch, "auto")
        self.assertEqual(dev.kind, "mps")
        self.assertEqual(dev.torch_device(), "mps")
        self.assertEqual(dev.dtype_name, "float16")
        self.assertEqual(dev.tile, 512)
        self.assertGreater(dev.free_memory_gb, 6.0)
        self.assertIn("Metal/MPS", dev.describe())

    def test_cpu_and_preferences(self):
        torch = FakeTorch(mps_available=False)
        dev = hardware.select_device(torch, "cpu")
        self.assertEqual(dev.kind, "cpu")
        self.assertEqual(dev.dtype_name, "float32")
        self.assertEqual(dev.tile, hardware.CPU_TILE)
        with self.assertRaises(HardwareError):
            hardware.select_device(torch, "mps")
        with self.assertRaises(HardwareError):
            hardware.select_device(torch, "bogus")

    def test_missing_torch_raises_helpful_error(self):
        import sys
        from unittest import mock

        with mock.patch.dict(sys.modules, {"torch": None}):
            with self.assertRaises(HardwareError):
                hardware.select_device(None, "auto")

    def test_torch_dtype_mapping(self):
        torch = FakeTorch()
        self.assertEqual(hardware.torch_dtype(torch, "float16"), torch.float16)
        self.assertEqual(hardware.torch_dtype(torch, "bfloat16"), torch.bfloat16)
        self.assertEqual(hardware.torch_dtype(torch, "float32"), torch.float32)


class SummaryTests(unittest.TestCase):
    def test_system_summary_fields(self):
        summary = hardware.system_summary()
        for key in ("platform", "cpu", "ram_gb", "gpus", "has_nvidia", "backend",
                    "download_estimate_gb", "torch_index"):
            self.assertIn(key, summary)
        self.assertGreater(summary["ram_gb"], 0)

    def test_download_estimates(self):
        self.assertEqual(hardware.default_download_estimate_gb("macos"), 2.7)
        self.assertEqual(hardware.default_download_estimate_gb("windows", True), 4.9)
        self.assertEqual(hardware.default_download_estimate_gb("windows", False), 2.3)


if __name__ == "__main__":
    unittest.main()
