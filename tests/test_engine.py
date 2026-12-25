"""Engine helper tests plus a gated real restore test (CAMERA_RESTORE_HEAVY=1)."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from camera_restore import engine, paths


class SizeAndTilingTests(unittest.TestCase):
    def test_target_size(self):
        self.assertEqual(engine.target_size(100, 80), (400, 320))
        self.assertEqual(engine.target_size(640, 480), (2560, 1920))
        w, h = engine.target_size(1000, 750)
        self.assertEqual(w, 2048)
        self.assertEqual(h, 1536)
        w, h = engine.target_size(3000, 2000)
        self.assertEqual((w, h), (3000, 2000))
        w, h = engine.target_size(2048, 1365)
        self.assertEqual(w, 2560)

    def test_starts_cover_image_with_overlap(self):
        ys = engine.starts(1000, 512, 336)
        self.assertEqual(ys[0], 0)
        self.assertEqual(ys[-1], 1000 - 512)
        for prev, nxt in zip(ys, ys[1:]):
            self.assertLessEqual(nxt, prev + 512)
        self.assertEqual(engine.starts(512, 512, 336), [0])
        self.assertEqual(engine.starts(300, 512, 336), [0])

    def test_is_oom_variants(self):
        self.assertTrue(engine._is_oom(RuntimeError("CUDA out of memory. Tried to allocate")))
        self.assertTrue(engine._is_oom(RuntimeError("MPS backend out of memory")))
        self.assertTrue(engine._is_oom(type("OutOfMemoryError", (Exception,), {})("boom")))
        self.assertFalse(engine._is_oom(RuntimeError("shape mismatch")))


class ClarityBlendTests(unittest.TestCase):
    def test_smooth_areas_lock_to_source_and_edges_follow_enhanced(self):
        h = w = 96
        src_arr = np.full((h, w, 3), 100, np.uint8)
        src_arr[:, w // 2:] = 190
        enh_arr = np.clip(src_arr.astype(np.int16) + 20, 0, 255).astype(np.uint8)
        src = Image.fromarray(src_arr)
        enh = Image.fromarray(enh_arr)
        out = engine.clarity_blend(src, enh)
        self.assertEqual(out.size, (w, h))
        self.assertEqual(out.mode, "RGB")
        arr = np.asarray(out)
        # Far from the edge high-pass energy is zero: weight is zero, so the
        # output is the bilateral-denoised source (100 / 190), not the +20 shift.
        self.assertEqual(tuple(arr[20, 20]), (100, 100, 100))
        self.assertEqual(tuple(arr[20, 75]), (190, 190, 190))
        # Near the edge both images share the same structure: weight > 0 and
        # the +20 tone of the enhanced image is partly pulled in.
        edge_zone = arr[40:56, 40:56].astype(np.int16)
        self.assertGreater(edge_zone[:, :20].max(), 102)
        # And the inputs are untouched.
        self.assertEqual(int(np.asarray(src)[20, 20, 0]), 100)


class OutputPathTests(unittest.TestCase):
    def test_output_names_and_collision_avoidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "photos" / "IMG_1234.JPG"
            src.parent.mkdir()
            src.write_bytes(b"x")
            out = root / "out"
            first = engine.choose_output_path(src, "clarity", output_dir=out)
            self.assertEqual(first, out / "IMG_1234_Clear.jpg")
            out.mkdir()
            first.write_bytes(b"x")
            second = engine.choose_output_path(src, "clarity", output_dir=out)
            self.assertEqual(second, out / "IMG_1234_Clear_2.jpg")
            self.assertEqual(engine.choose_output_path(src, "restore", output_dir=out),
                             out / "IMG_1234_Enhanced.jpg")
            png = root / "photos" / "shot.png"
            self.assertEqual(engine.choose_output_path(png, "clarity", output_dir=out).name,
                             "shot_Clear.png")
            explicit = root / "elsewhere" / "custom.png"
            self.assertEqual(engine.choose_output_path(src, "clarity", explicit, out), explicit)
            self.assertEqual(engine.choose_output_path(src, "clarity", output_dir=src.parent),
                             src.parent / "IMG_1234_Clear.jpg")


class ImageIOTests(unittest.TestCase):
    def test_prepare_image_rgb_alpha_and_icc(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "alpha.png"
            arr = np.zeros((64, 64, 4), np.uint8)
            arr[..., 0] = 200
            arr[..., 3] = 128
            Image.fromarray(arr, "RGBA").save(path)
            rgb, alpha, icc = engine.prepare_image(path)
            self.assertEqual(rgb.mode, "RGB")
            self.assertEqual(rgb.size, (64, 64))
            self.assertIsNotNone(alpha)
            self.assertEqual(alpha.getextrema(), (128, 128))
            self.assertIsNone(icc)

    def test_prepare_image_rejects_invalid_small_and_animated(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.jpg"
            bad.write_bytes(b"not an image")
            with self.assertRaises(engine.RestoreError):
                engine.prepare_image(bad)
            tiny = Path(tmp) / "tiny.png"
            Image.new("RGB", (8, 8), (10, 20, 30)).save(tiny)
            with self.assertRaises(engine.RestoreError):
                engine.prepare_image(tiny)
            frames = [Image.new("RGB", (64, 64), c) for c in ((255, 0, 0), (0, 255, 0))]
            gif = Path(tmp) / "anim.gif"
            frames[0].save(gif, save_all=True, append_images=frames[1:], duration=100, loop=0)
            with self.assertRaises(engine.RestoreError):
                engine.prepare_image(gif)

    def test_heic_roundtrip_if_available(self):
        try:
            import pillow_heif  # noqa: F401
        except ImportError:
            self.skipTest("pillow-heif not installed")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "phone.heic"
            Image.new("RGB", (80, 60), (90, 120, 150)).save(path, format="HEIF")
            rgb, alpha, icc = engine.prepare_image(path)
            self.assertEqual(rgb.size, (80, 60))
            self.assertIsNone(alpha)

    def test_save_photo_roundtrip_and_alpha(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = Image.new("RGB", (70, 50), (12, 34, 56))
            alpha = Image.new("L", (70, 50), 200)
            png = root / "sub" / "out.png"
            engine.save_photo(img, png, ".png", alpha=alpha)
            loaded = Image.open(png)
            self.assertEqual(loaded.size, (70, 50))
            self.assertEqual(loaded.mode, "RGBA")
            self.assertEqual(loaded.getchannel("A").getextrema(), (200, 200))
            self.assertFalse(png.with_name(png.name + ".tmp").exists())
            jpg = root / "out.jpg"
            engine.save_photo(img, jpg, ".jpg", alpha=alpha)
            self.assertEqual(Image.open(jpg).size, (70, 50))

    def test_process_image_unknown_mode(self):
        with self.assertRaises(engine.RestoreError):
            engine.process_image(Image.new("RGB", (32, 32)), "bogus")


class HeavyRestoreTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("CAMERA_RESTORE_HEAVY") == "1",
                         "set CAMERA_RESTORE_HEAVY=1 for real model inference")
    def test_real_model_deep_hash_check(self):
        from camera_restore import models

        self.assertEqual(models.missing_models(paths.models_dir(), deep=True), [])

    @unittest.skipUnless(os.environ.get("CAMERA_RESTORE_HEAVY") == "1",
                         "set CAMERA_RESTORE_HEAVY=1 for real model inference")
    def test_real_restore_and_clarity_on_this_device(self):
        from camera_restore import hardware

        # Tests run CPU-only; the GPU may be busy with other work.
        cpu = hardware.DeviceInfo("cpu", hardware.cpu_name(), None,
                                  hardware.total_ram_gb() or None, None, 512, "float32")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "sample.png"
            grad = np.zeros((72, 96, 3), np.uint8)
            grad[:, :, 0] = np.linspace(30, 220, 96, dtype=np.uint8)[None, :]
            grad[:, :, 1] = 120
            grad[:, :, 2] = 90
            grad[20:50, 30:60] = (220, 200, 70)
            Image.fromarray(grad).save(src)
            out = root / "out"
            for mode in ("clarity", "restore"):
                info = engine.process_file(src, mode=mode, models_dir=paths.models_dir(),
                                           output_dir=out, device=cpu)
                self.assertTrue(Path(info["output_path"]).is_file())
                self.assertEqual(Path(info["output_path"]).suffix, ".png")
                self.assertEqual(info["mode"], mode)
                self.assertEqual(info["device_kind"], "cpu")
                if mode == "clarity":
                    self.assertIn("clarity", info["model_used"])
                    result = Image.open(info["output_path"])
                    self.assertEqual(result.size, (info["width"], info["height"]))
                    self.assertGreaterEqual(result.size[0], 384)
                # Restore branch should not mention clarity.
                else:
                    self.assertNotIn("clarity", info["model_used"])


if __name__ == "__main__":
    unittest.main()
