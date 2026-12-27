"""下载与缓存逻辑使用内存响应，CI 无需获取真实模型。"""

import hashlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import download_weights as weights


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.version = "v1.0.1"
        self.enterContext(patch.object(weights, "SIZE", 4))
        self.enterContext(patch.object(weights, "SHA256", hashlib.sha256(b"data").hexdigest()))

    @patch("download_weights.urlopen")
    def test_verified_cache_and_version_isolation(self, request):
        request.side_effect = [io.BytesIO(b"data"), io.BytesIO(b"data")]
        first = weights.download(self.version, self.root)
        self.assertEqual(first.read_bytes(), b"data")
        self.assertEqual(first, weights.download(self.version, self.root))
        request.assert_called_once_with(f"{weights.RELEASES}/v1.0.1/model_emotion_class_v1.0.1.keras", timeout=60)
        other = weights.download("v1.0.2", self.root)
        self.assertEqual(other.name, "model_emotion_class.keras")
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
        target = self.root / self.version / weights.FILENAMES[self.version]
        target.parent.mkdir()
        target.write_bytes(b"fake")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            weights.download(self.version, self.root)
        self.assertEqual(target.read_bytes(), b"fake")
        request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
