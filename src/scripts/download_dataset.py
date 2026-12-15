
"""
Tải CASIA-Iris-Thousand (kagglehub) → data.datasets.thousand.root, kiểm tra đủ 1000 người × 2 mắt × 10 ảnh 640×480.

Chạy: cd v2 && python scripts/download_dataset.py        # chỉ cần lần đầu
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # v2/ — chạy được cả khi chưa pip install -e

import shutil
from collections import Counter

import kagglehub
from PIL import Image

from iris.config import load_config, resolve

N_SUBJECTS = 1000
EYES = {"L", "R"}
IMGS_PER_EYE = 10
SIZE = (640, 480)


def download(dst: Path):
    if dst.exists() and check(dst):
        print("Data existed")
        return
    try:
        path = Path(kagglehub.dataset_download("achampetasonali/casia-iris-thousand"))
    except Exception as e:
        sys.exit(f"Download failed, {e}")
    src = path / "CASIA-Iris-Thousand"
    try:
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("Thumbs.db"), dirs_exist_ok=True)
    except (shutil.Error, FileExistsError, OSError) as e:
        sys.exit(f"Copy Failed {e}")
    print(f"Success installed in {dst}")


def check(dst: Path):
    imgs = sorted(dst.glob("*/*/*.jpg"))
    if not imgs:
        return False
    each_eye = Counter((p.parent.parent.name, p.parent.name) for p in imgs)
    subjects = {s for s, _ in each_eye.keys()}
    eyes = {e for _, e in each_eye.keys()}
    if len(subjects) != N_SUBJECTS:
        return False
    if eyes != EYES:
        return False
    if set(each_eye.values()) != {IMGS_PER_EYE}:
        return False
    for p in imgs:
        with Image.open(p) as im:
            if im.size != SIZE:
                return False
    return True


if __name__ == "__main__":
    cfg = load_config()
    dst = resolve(cfg["data"]["datasets"]["thousand"]["root"])
    download(dst)
