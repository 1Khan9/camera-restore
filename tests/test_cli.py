"""CLI and app helper tests using the real module entry points."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from camera_restore import app as gui_app
from camera_restore import models, paths


def run_cli(args, env=None, cwd=None):
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    return subprocess.run([sys.executable, "-m", "camera_restore.cli", *args],
                          capture_output=True, text=True, env=full_env, cwd=cwd, timeout=60)


class CliTests(unittest.TestCase):
    def test_version(self):
        result = run_cli(["--version"])
        self.assertEqual(result.returncode, 0)
        self.assertIn("Camera Restore", result.stdout)

    def test_check_before_setup_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_cli(["--check", "--json"], env={"CAMERA_RESTORE_HOME": tmp})
            self.assertEqual(result.returncode, 1)
            report = json.loads(result.stdout)
            self.assertFalse(report["setup_complete"])
            self.assertTrue(report["missing_models"])
            self.assertEqual(report["config"]["install_dir"], tmp)

    def test_check_after_fake_setup_returns_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            cfg = paths.default_config(home)
            models_dir = Path(tmp) / "models"
            models.sync_bundled_assets(models_dir)
            for item in models.MODEL_FILES:
                if item.urls:
                    path = models_dir / item.name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("wb") as handle:
                        handle.truncate(item.size)
            cfg["models_dir"] = str(models_dir)
            paths.save_config(cfg, home)
            python = paths.venv_python(cfg, home)
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text("#!/bin/sh\n", encoding="utf-8")
            paths.mark_setup_complete(cfg, home)
            result = run_cli(["--check", "--json"], env={"CAMERA_RESTORE_HOME": str(home)})
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertTrue(report["setup_complete"])
            self.assertEqual(report["missing_models"], [])

    def test_restore_before_models_exits_3(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "photo.jpg"
            photo.write_bytes(b"fake")
            result = run_cli([str(photo), "--out", str(Path(tmp) / "out")],
                             env={"CAMERA_RESTORE_HOME": str(Path(tmp) / "home")})
            self.assertEqual(result.returncode, 3)
            self.assertIn("models are not ready", result.stderr)

    def test_bad_tile_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "photo.jpg"
            photo.write_bytes(b"fake")
            result = run_cli([str(photo), "--tile", "100"],
                             env={"CAMERA_RESTORE_HOME": str(Path(tmp) / "home")})
            self.assertEqual(result.returncode, 2)
            self.assertIn("--tile", result.stderr)

    @unittest.skipUnless(os.environ.get("CAMERA_RESTORE_HEAVY") == "1",
                         "set CAMERA_RESTORE_HEAVY=1 for real model inference")
    def test_real_cli_restore_cpu_only(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "cli sample.png"
            Image.new("RGB", (80, 60), (60, 120, 180)).save(src)
            out = root / "out"
            result = run_cli([str(src), "--out", str(out), "--mode", "clarity",
                              "--device", "cpu", "--tile", "512", "--json"])
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["errors"], [])
            info = payload["results"][0]
            self.assertEqual(info["device_kind"], "cpu")
            self.assertEqual(info["mode"], "clarity")
            self.assertTrue(Path(info["output_path"]).is_file())
            self.assertTrue(Path(info["output_path"]).name.startswith("cli sample_Clear"))


class AppHelperTests(unittest.TestCase):
    def test_filter_photos_keeps_supported_unique_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "a.JPG"
            b = root / "b.heic"
            c = root / "notes.txt"
            for p in (a, b, c):
                p.write_bytes(b"x")
            photos = gui_app.filter_photos([str(a), str(c), str(b), str(a)])
            self.assertEqual([p.name for p in photos], ["a.JPG", "b.heic"])

    def test_module_imports_without_display(self):
        import camera_restore.wizard as wizard
        import camera_restore.launcher as launcher
        import camera_restore.bootstrap as bootstrap

        self.assertTrue(callable(wizard.main))
        self.assertTrue(callable(launcher.main))
        self.assertTrue(callable(bootstrap.main) if hasattr(bootstrap, "main") else
                        callable(bootstrap.headless_main))


if __name__ == "__main__":
    unittest.main()
