"""Resumable downloader tests against a real local HTTP server."""

import hashlib
import http.server
import socketserver
import tempfile
import threading
import time
import unittest
from pathlib import Path

from camera_restore import net

DATA = bytes(range(256)) * 1200  # 307,200 bytes
DIGEST = hashlib.sha256(DATA).hexdigest()


class Handler(http.server.BaseHTTPRequestHandler):
    counters: dict[str, int] = {}
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def _send(self, code, payload=b"", headers=None):
        self.send_response(code)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if payload:
            self.wfile.write(payload)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/file":
            range_header = self.headers.get("Range")
            if range_header and range_header.startswith("bytes="):
                start = int(range_header.split("=")[1].split("-")[0])
                body = DATA[start:]
                with self.lock:
                    self.counters["ranged"] = self.counters.get("ranged", 0) + 1
                self._send(206, body, {"Content-Range": f"bytes {start}-{len(DATA) - 1}/{len(DATA)}"})
            else:
                self._send(200, DATA)
        elif path == "/flaky":
            with self.lock:
                self.counters["flaky"] = self.counters.get("flaky", 0) + 1
                count = self.counters["flaky"]
            if count <= 2:
                self._send(503, b"busy")
            else:
                self._send(200, DATA)
        elif path == "/corrupt":
            with self.lock:
                self.counters["corrupt"] = self.counters.get("corrupt", 0) + 1
            self._send(200, b"x" * len(DATA))
        elif path == "/slow":
            self._send(200, DATA)
        else:
            self._send(404, b"missing")


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class DownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = Server(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        Handler.counters.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def test_download_verifies_hash_and_writes_atomically(self):
        dest = self.dir / "nested" / "video.bin"
        seen = []
        result = net.download(self.url("/file"), dest, sha256=DIGEST, size=len(DATA),
                              progress=lambda got, total: seen.append((got, total)),
                              backoff_base=0.01)
        self.assertEqual(result, dest)
        self.assertEqual(dest.read_bytes(), DATA)
        self.assertFalse(dest.with_name(dest.name + ".part").exists())
        self.assertTrue(seen)
        self.assertEqual(seen[-1][0], len(DATA))

    def test_download_resumes_existing_part_with_range(self):
        dest = self.dir / "resume.bin"
        part = dest.with_name(dest.name + ".part")
        part.write_bytes(DATA[:100_000])
        net.download(self.url("/file"), dest, sha256=DIGEST, size=len(DATA), backoff_base=0.01)
        self.assertEqual(dest.read_bytes(), DATA)
        self.assertGreaterEqual(Handler.counters.get("ranged", 0), 1)
        self.assertFalse(part.exists())

    def test_transient_errors_are_retried(self):
        dest = self.dir / "flaky.bin"
        net.download(self.url("/flaky"), dest, sha256=DIGEST, size=len(DATA),
                     retries=3, backoff_base=0.01)
        self.assertEqual(dest.read_bytes(), DATA)
        self.assertEqual(Handler.counters["flaky"], 3)

    def test_non_transient_http_error_fails(self):
        dest = self.dir / "missing.bin"
        with self.assertRaises(net.DownloadError):
            net.download(self.url("/missing"), dest, backoff_base=0.01)
        self.assertFalse(dest.exists())

    def test_hash_mismatch_raises_and_removes_partial(self):
        dest = self.dir / "corrupt.bin"
        with self.assertRaises(net.DownloadError):
            net.download(self.url("/corrupt"), dest, sha256=DIGEST, size=len(DATA),
                         backoff_base=0.01)
        self.assertFalse(dest.exists())
        self.assertFalse(dest.with_name(dest.name + ".part").exists())

    def test_size_mismatch_fails(self):
        dest = self.dir / "wrong-size.bin"
        with self.assertRaises(net.DownloadError):
            net.download(self.url("/file"), dest, size=len(DATA) + 1, retries=1, backoff_base=0.01)
        self.assertFalse(dest.exists())

    def test_cancel_stops_download(self):
        dest = self.dir / "cancel.bin"
        state = {"cancel": False}

        def on_progress(got, total):
            if got > 0:
                state["cancel"] = True

        with self.assertRaises(net.DownloadCancelled):
            net.download(self.url("/file"), dest, sha256=DIGEST, size=len(DATA),
                         progress=on_progress, cancel=lambda: state["cancel"], backoff_base=0.01)
        self.assertFalse(dest.exists())

    def test_sha256_file_matches_hashlib(self):
        path = self.dir / "hash.bin"
        path.write_bytes(DATA)
        self.assertEqual(net.sha256_file(path), DIGEST)


if __name__ == "__main__":
    unittest.main()
