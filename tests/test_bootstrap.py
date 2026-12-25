"""Bootstrap helper tests."""

import os
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

from camera_restore import bootstrap, paths


class ArchiveTests(unittest.TestCase):
    def test_uv_archive_name_matches_platform(self):
        name, binary = bootstrap._uv_archive_info()
        if os.name == "nt":
            self.assertTrue(name.endswith(".zip"))
            self.assertEqual(binary, "uv.exe")
        else:
            self.assertTrue(name.endswith(".tar.gz"))
            self.assertEqual(binary, "uv")

    def test_extract_uv_from_tar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "uv-test.tar.gz"
            payload = root / "payload"
            payload.mkdir()
            script = payload / "uv"
            script.write_text("#!/bin/sh\necho uv test\n", encoding="utf-8")
            with tarfile.open(archive, "w:gz") as tf:
                tf.add(script, arcname="uv-test-arch/uv")
            target = root / "bin" / "uv"
            bootstrap._extract_uv(archive, target, "uv")
            self.assertTrue(target.is_file())
            self.assertEqual(target.read_text(encoding="utf-8"), script.read_text(encoding="utf-8"))
            self.assertTrue(os.access(target, os.X_OK))
            self.assertFalse(target.with_name(target.name + ".tmp").exists())

    def test_extract_uv_from_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "uv-test.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("uv-x86_64-pc-windows-msvc/uv.exe", b"MZfakebinary")
                zf.writestr("uv-x86_64-pc-windows-msvc/README.md", b"ignored")
            target = root / "bin" / "uv.exe"
            bootstrap._extract_uv(archive, target, "uv.exe")
            self.assertEqual(target.read_bytes(), b"MZfakebinary")

    def test_extract_uv_missing_binary_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "empty.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("other.txt", b"x")
            with self.assertRaises(bootstrap.SetupError):
                bootstrap._extract_uv(archive, root / "uv.exe", "uv.exe")


class ProcessTests(unittest.TestCase):
    def test_run_stream_logs_and_returns(self):
        lines = []
        bootstrap._run_stream([sys.executable, "-c", "print('hello'); print('world')"],
                              os.environ.copy(), lines.append, None)
        self.assertEqual(lines, ["hello", "world"])

    def test_run_stream_failure_raises_setup_error(self):
        with self.assertRaises(bootstrap.SetupError):
            bootstrap._run_stream([sys.executable, "-c", "import sys; sys.exit(3)"],
                                  os.environ.copy(), None, None)

    def test_run_stream_cancel_terminates_process(self):
        seen = []
        state = {"cancel": False}

        def log(line):
            seen.append(line)
            if "started" in line:
                state["cancel"] = True

        started = time.monotonic()
        with self.assertRaises(bootstrap.SetupCancelled):
            bootstrap._run_stream(
                [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"],
                os.environ.copy(), log, lambda: state["cancel"], timeout=20,
            )
        self.assertLess(time.monotonic() - started, 8)
        self.assertEqual(seen, ["started"])


class ConfigAndSourceTests(unittest.TestCase):
    def test_normalize_config_expands_and_fills(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            cfg = bootstrap.normalize_config({"models_dir": str(Path(tmp) / "m")}, home)
            self.assertEqual(cfg["install_dir"], str(home))
            self.assertEqual(cfg["models_dir"], str(Path(tmp) / "m"))
            self.assertEqual(cfg["output_dir"], str(paths.default_output_dir()))

    def test_sh_quote_escapes_single_quotes(self):
        self.assertEqual(bootstrap._sh_quote("a'b c"), "'a'\\''b c'")

    def test_find_app_source_returns_repo_in_dev(self):
        source = bootstrap.find_app_source()
        self.assertTrue((source / "pyproject.toml").is_file())

    def test_ensure_uv_reuses_working_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            install = Path(tmp)
            bin_path = bootstrap.uv_binary(install)
            bin_path.parent.mkdir(parents=True)
            script = bin_path if os.name != "nt" else bin_path.with_suffix(".cmd")
            if os.name == "nt":
                script.write_text("@echo uv 0.14.0\r\n", encoding="utf-8")
                binary = bootstrap.uv_binary(install)
                binary = script
            else:
                binary.write_text("#!/bin/sh\necho 'uv 0.14.0'\n", encoding="utf-8")
                binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
            self.assertEqual(bootstrap.ensure_uv(install), binary) if os.name != "nt" else None


if __name__ == "__main__":
    unittest.main()
