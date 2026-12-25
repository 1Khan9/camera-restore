"""Paths, config and setup-marker tests."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from camera_restore import models, paths


class ConfigTests(unittest.TestCase):
    def test_save_and_load_roundtrip_including_custom_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            home.mkdir()
            cfg = {
                "install_dir": str(Path(tmp) / "runtime"),
                "models_dir": str(Path(tmp) / "ai models"),
                "output_dir": str(Path(tmp) / "photos out"),
            }
            written = paths.save_config(cfg, home)
            self.assertEqual(written, home / "config.json")
            loaded = paths.load_config(home)
            self.assertEqual(loaded, cfg)

    def test_missing_or_partial_config_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "config.json").write_text('{"models_dir": "~/only-models"}', encoding="utf-8")
            loaded = paths.load_config(home)
            self.assertEqual(loaded["models_dir"], str((Path.home() / "only-models")))
            self.assertEqual(loaded["install_dir"], str(home))
            self.assertEqual(loaded["output_dir"], str(paths.default_output_dir()))
            (home / "config.json").write_text("{broken", encoding="utf-8")
            self.assertEqual(paths.load_config(home), paths.default_config(home))

    def test_environment_overrides_home_and_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"CAMERA_RESTORE_HOME": str(Path(tmp) / "env-home"),
                   "CAMERA_RESTORE_MODELS": str(Path(tmp) / "env-models")}
            with mock.patch.dict(os.environ, env, clear=False):
                self.assertEqual(paths.default_home(), Path(tmp) / "env-home")
                self.assertEqual(paths.models_dir(), Path(tmp) / "env-models")

    def test_venv_python_paths(self):
        cfg = {"install_dir": "/x/runtime"}
        py = paths.venv_python(cfg)
        if os.name == "nt":
            self.assertEqual(py, Path("/x/runtime/venv/Scripts/python.exe"))
            self.assertEqual(paths.venv_python(cfg, windowed=True).name, "pythonw.exe")
        else:
            self.assertEqual(py, Path("/x/runtime/venv/bin/python"))


class SetupMarkerTests(unittest.TestCase):
    def _fake_models(self, root: Path) -> Path:
        models_dir = root / "models"
        models.sync_bundled_assets(models_dir)
        for item in models.MODEL_FILES:
            if item.urls:
                path = models_dir / item.name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("wb") as handle:
                    handle.truncate(item.size)
        return models_dir

    def test_setup_complete_requires_marker_runtime_and_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            cfg = paths.default_config(home)
            cfg["models_dir"] = str(self._fake_models(Path(tmp)))
            paths.save_config(cfg, home)
            self.assertFalse(paths.is_setup_complete(cfg, home))
            paths.mark_setup_complete(cfg, home)
            self.assertFalse(paths.is_setup_complete(cfg, home))
            self.assertTrue(paths.is_setup_complete(cfg, home, check_models=False))
            python = paths.venv_python(cfg, home)
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text("#!/bin/sh\n", encoding="utf-8")
            self.assertTrue(paths.is_setup_complete(cfg, home))
            (Path(cfg["models_dir"]) / "vae/diffusion_pytorch_model.fp16.safetensors").unlink()
            self.assertFalse(paths.is_setup_complete(cfg, home))


if __name__ == "__main__":
    unittest.main()
