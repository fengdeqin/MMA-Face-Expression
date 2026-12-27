"""下载原仓库的七分类 Keras 模型并校验 SHA-256，无须安装训练依赖。"""

import argparse
import hashlib
import tempfile
from pathlib import Path
from http.client import HTTPException
from urllib.request import urlopen

RELEASES = "https://github.com/fengdeqin/MMA-Face-Expression/releases/download"
# 旧仓库 1.0.1 和 1.0.2 根目录的模型逐字节一致，Release 中的文件名不同。
FILENAMES = {
    "v1.0.1": "model_emotion_class_v1.0.1.keras",
    "v1.0.2": "model_emotion_class.keras",
}
SIZE = 75_939_238
SHA256 = "f72a2be74543bcb32d8d8c9072c1a90a10884cb7b535087a8bd518b508e90b5f"


def verify(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f"{path.name} 文件大小不匹配")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"{path.name} SHA-256 不匹配")


def download(version, root):
    directory = root / version
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / FILENAMES[version]
    if path.exists():
        try:
            verify(path)
        except ValueError as exc:
            raise ValueError(f"{exc}，已保留原文件。请移走 {path} 再重试") from exc
        return path

    url = f"{RELEASES}/{version}/{path.name}"
    # 同一文件系统内先校验再发布，中断时不留下可误用的权重。
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        pending = Path(tmp) / path.name
        with urlopen(url, timeout=60) as response, pending.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                if output.tell() > SIZE:
                    raise ValueError(f"{path.name} 超过预期大小")
        verify(pending)
        path.hardlink_to(pending)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=FILENAMES, default="v1.0.1")
    parser.add_argument("--output", type=Path, default=Path("runs/weights"), help="按版本分目录保存")
    args = parser.parse_args(argv)
    try:
        path = download(args.version, args.output)
    except (OSError, HTTPException, ValueError) as exc:
        parser.exit(1, f"下载或校验失败，{exc}\n")
    print(f"七分类 Keras 模型 SHA-256 OK  {path}")


if __name__ == "__main__":
    main()
