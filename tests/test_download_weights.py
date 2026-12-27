"""下载与缓存逻辑使用内存响应，CI 无需获取真实模型。"""

import hashlib
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import download_weights as weights


class ReleaseStatusTests(unittest.TestCase):
    @patch("download_weights.urlopen")
    def test_unpublished_versions_do_not_touch_network_or_cache(self, request):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "weights"
            for version in ("v1.0.1", "v1.0.2"):
                with self.subTest(version=version), redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as exc:
                        weights.main(["--version", version, "--output", str(root)])
                    self.assertEqual(exc.exception.code, 1)
                    self.assertIn(f"{version} 尚未发布", stderr.getvalue())
            self.assertFalse(root.exists())
        request.assert_not_called()

    @patch("download_weights.urlopen")
    def test_list_offline(self, request):
        with redirect_stdout(io.StringIO()) as stdout:
            weights.main(["--list"])
        for version in ("v1.0.1", "v1.0.2"):
            self.assertIn(f"{version}  尚未发布", stdout.getvalue())
        request.assert_not_called()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.version = "v1.0.1"
        self.asset = weights.Checkpoint("best.pth", 4, hashlib.sha256(b"data").hexdigest())
        self.enterContext(patch.dict(weights.CHECKPOINTS, {
            self.version: self.asset, "v1.0.2": self.asset,
        }))

    @patch("download_weights.urlopen")
    def test_verified_cache_and_version_isolation(self, request):
        request.side_effect = [io.BytesIO(b"data"), io.BytesIO(b"data")]
        first = weights.download(self.version, self.root)
        self.assertEqual(first.read_bytes(), b"data")
        self.assertEqual(first, weights.download(self.version, self.root))
        request.assert_called_once_with(f"{weights.RELEASES}/v1.0.1/best.pth", timeout=60)
        other = weights.download("v1.0.2", self.root)
        self.assertEqual(other, self.root / "v1.0.2" / self.asset.filename)
        self.assertEqual(other.read_bytes(), b"data")

    @patch("download_weights.urlopen")
    def test_incomplete_oversized_and_wrong_digest(self, request):
        for data in (b"da", b"extra", b"fake"):
            with self.subTest(data=data):
                request.return_value = io.BytesIO(data)
                with self.assertRaises(ValueError):
                    weights.download(self.version, self.root)
                self.assertFalse(list((self.root / self.version).iterdir()))

    @patch("download_weights.urlopen")
    def test_existing_bad_file_preserved(self, request):
        target = self.root / self.version / self.asset.filename
        target.parent.mkdir()
        target.write_bytes(b"fake")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            weights.download(self.version, self.root)
        self.assertEqual(target.read_bytes(), b"fake")
        request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
