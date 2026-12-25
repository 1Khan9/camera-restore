"""Model manifest and verification tests."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from camera_restore import models, net


class ModelManifestTests(unittest.TestCase):
    def test_manifest_has_expected_big_files_and_urls(self):
        by_name = {item.name: item for item in models.MODEL_FILES}
        unet = by_name["unet_full/diffusion_pytorch_model.safetensors"]
        vae = by_name["vae/diffusion_pytorch_model.fp16.safetensors"]
        self.assertEqual(unet.size, 1731904736)
        self.assertTrue(any("huggingface.co/ndtran0101/pisa-sr-diffusers" in u for u in unet.urls))
        self.assertEqual(vae.size, 167335342)
        self.assertTrue(any("github.com/1Khan9/camera-restore/releases/download/models-v1" in u
                            for u in vae.urls))
        self.assertEqual(models.DOWNLOAD_BYTES, unet.size + vae.size)
        self.assertEqual(models.TOTAL_BYTES, sum(i.size for i in models.MODEL_FILES))

    def test_sync_bundled_assets_copies_and_verifies(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "models"
            models.sync_bundled_assets(target)
            for item in models.MODEL_FILES:
                if item.asset is None:
                    continue
                path = target / item.name
                self.assertTrue(path.is_file(), item.name)
                self.assertEqual(net.sha256_file(path), item.sha256)
            missing = models.missing_models(target)
            self.assertEqual(sorted(missing), [
                "unet_full/diffusion_pytorch_model.safetensors",
                "vae/diffusion_pytorch_model.fp16.safetensors",
            ])
            # Re-sync should be a no-op and overwrite a corrupted asset.
            (target / "empty_prompt_embed.safetensors").write_bytes(b"bad")
            models.sync_bundled_assets(target)
            self.assertEqual((target / "empty_prompt_embed.safetensors").stat().st_size, 157792)


class EnsureModelsTests(unittest.TestCase):
    def test_ensure_models_reuses_verified_files_and_skips_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            models.sync_bundled_assets(models_dir)
            stamp = {}
            for item in models.MODEL_FILES:
                if item.urls:
                    path = models_dir / item.name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("wb") as handle:
                        handle.truncate(item.size)
                    models._write_stamp(models_dir, item, path)
            updates = []
            with mock.patch.object(models.net, "download",
                                   side_effect=AssertionError("should not download")):
                result = models.ensure_models(
                    models_dir,
                    progress=lambda fraction, message: updates.append((fraction, message)),
                )
            self.assertEqual(result["downloaded"], [])
            self.assertEqual(result["models_dir"], str(models_dir))
            self.assertEqual(updates[-1][0], 1.0)
            self.assertIn("ready", updates[-1][1].lower())

    def test_changed_mtime_invalidates_stamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            item = [i for i in models.MODEL_FILES if i.urls][0]
            path = models_dir / item.name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as handle:
                handle.truncate(item.size)
            models._write_stamp(models_dir, item, path)
            self.assertTrue(models._trusted(models_dir, item, path, models._read_stamp(models_dir)))
            import os
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
            self.assertFalse(models._trusted(models_dir, item, path, models._read_stamp(models_dir)))

    def test_shutil_copy_asset_fallback_present_in_package(self):
        for name in ("empty_prompt_embed.safetensors", "face_detection_yunet_2023mar.onnx",
                     "unet_full/config.json", "vae/config.json"):
            self.assertTrue((models.ASSETS_DIR / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
