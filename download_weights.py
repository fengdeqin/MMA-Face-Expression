"""查看各版本的 PyTorch 权重发布状态，下载已发布的检查点并校验 SHA-256。"""

import argparse
import hashlib
import tempfile
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

RELEASES = "https://github.com/fengdeqin/MMA-Face-Expression/releases/download"


@dataclass(frozen=True)
class Checkpoint:
    filename: str
    size: int
    sha256: str


# 只有经核验的发布附件才可下载。None 表示该版本没有配套检查点。
CHECKPOINTS: dict[str, Checkpoint | None] = {"v1.0.1": None, "v1.0.2": None}


def verify(path, asset):
    if path.stat().st_size != asset.size:
        raise ValueError(f"{path.name} 文件大小不匹配")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != asset.sha256:
        raise ValueError(f"{path.name} SHA-256 不匹配")


def download(version, root):
    asset = CHECKPOINTS[version]
    if asset is None:
        raise ValueError(f"{version} 尚未发布 PyTorch 权重。复评需使用对应实验的本地 best.pth。")
    directory = root / version
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / asset.filename
    if path.exists():
        try:
            verify(path, asset)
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
                if output.tell() > asset.size:
                    raise ValueError(f"{path.name} 超过预期大小")
        verify(pending, asset)
        path.hardlink_to(pending)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="离线列出各版本的权重状态")
    mode.add_argument("--version", choices=CHECKPOINTS, default="v1.0.1")
    parser.add_argument("--output", type=Path, default=Path("runs/weights"), help="按版本分目录保存")
    args = parser.parse_args(argv)
    if args.list:
        for version, asset in CHECKPOINTS.items():
            status = asset.filename if asset else "尚未发布 PyTorch 权重"
            print(f"{version}  {status}")
        return
    try:
        path = download(args.version, args.output)
    except (OSError, HTTPException, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"PyTorch SHA-256 OK  {path}")


if __name__ == "__main__":
    main()
