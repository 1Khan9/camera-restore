"""Wizard pure-logic tests (no Tk windows)."""

import os
import stat
import tempfile
import unittest
from pathlib import Path

from camera_restore import wizard


class FolderValidationTests(unittest.TestCase):
    def test_empty_folder_is_rejected(self):
        path, error = wizard.validate_folder("   ", "AI models folder")
        self.assertIsNone(path)
        self.assertIn("AI models folder", error)

    def test_new_folder_is_created_and_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "a" / "b models"
            path, error = wizard.validate_folder(str(target), "Models")
            self.assertIsNone(error)
            self.assertEqual(path, target)
            self.assertTrue(target.is_dir())
            self.assertEqual(list(target.iterdir()), [])

    def test_file_instead_of_folder_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            file_path = Path(tmp) / "notafolder"
            file_path.write_text("x", encoding="utf-8")
            path, error = wizard.validate_folder(str(file_path), "Photos")
            self.assertIsNone(path)
            self.assertIn("not usable", error)

    @unittest.skipIf(os.name == "nt" or
                     (hasattr(os, "geteuid") and os.geteuid() == 0),
                     "read-only directory bits are not enforced the same way on Windows/root")
    def test_readonly_folder_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "locked"
            folder.mkdir()
            folder.chmod(stat.S_IRUSR | stat.S_IXUSR)
            try:
                path, error = wizard.validate_folder(str(folder), "Photos")
                self.assertIsNone(path)
                self.assertIn("not writable", error)
            finally:
                folder.chmod(stat.S_IRWXU)

    def test_expanduser_supported(self):
        path, error = wizard.validate_folder("~", "Home")
        self.assertIsNone(error)
        self.assertEqual(path, Path.home().absolute())


class SpaceTests(unittest.TestCase):
    def test_runtime_space_by_platform(self):
        self.assertEqual(wizard.runtime_space_gb({"platform": "macOS"}), 1.6)
        self.assertEqual(wizard.runtime_space_gb({"platform": "Windows", "has_nvidia": True}), 6.5)
        self.assertEqual(wizard.runtime_space_gb({"platform": "Windows", "has_nvidia": False}), 1.4)

    def test_space_needed_combines_same_volume(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "install"
            b = Path(tmp) / "models"
            a.mkdir()
            b.mkdir()
            self.assertTrue(wizard.same_filesystem(a, b))
            summary = {"platform": "macOS", "has_nvidia": False}
            self.assertEqual(wizard.space_needed_gb(summary, a, b), 3.8)
            summary = {"platform": "Windows", "has_nvidia": True}
            self.assertEqual(wizard.space_needed_gb(summary, a, b), 8.7)


if __name__ == "__main__":
    unittest.main()
