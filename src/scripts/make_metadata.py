"""
Quét ảnh gốc 2 bộ → data.metadata (path, dataset, subject, eye, class_id, split, v1_test), chia theo NGƯỜI.
Split đã cố định — chạy lại chỉ khi đổi dataset; test_metadata kiểm tra file đang có khớp với kết quả quét.

Chạy: cd v2 && python scripts/make_metadata.py              # file đã có → dừng, trừ khi --overwrite
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # v2/ — chạy được cả khi chưa pip install -e

import argparse

import pandas as pd

from iris.config import load_config, resolve
from iris.data.metadata import scan, build_metadata


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Tạo metadata.csv + split")
    ap.add_argument("--overwrite", action="store_true", help="ghi đè metadata.csv đang có (mọi kết quả cũ dựa trên split này)")
    args = ap.parse_args()
    cfg = load_config()
    out = resolve(cfg["data"]["metadata"])
    if out.exists() and not args.overwrite:
        sys.exit(f"{out} đã có — split đang dùng cho mọi kết quả; thêm --overwrite nếu thật sự muốn tạo lại")
    df = build_metadata(cfg, scan(cfg))

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    pd.set_option("display.width", 500)
    stats = df.groupby(["dataset", "split"]).agg(people=("subject", "nunique"), images=("path", "size"))
    print(stats)

    # Mắt có ≤ gallery_per_eye ảnh → lúc đánh giá toàn bộ vào gallery, không còn probe (chỉ làm distractor)
    gpe = cfg["split"]["gallery_per_eye"]                # {dataset: N}
    per_eye = df[df.split != "train"].groupby(["dataset", "class_id"]).size()
    no_probe = (per_eye <= per_eye.index.get_level_values("dataset").map(gpe)).groupby("dataset").sum()
    print(f"\nMắt không có probe (gallery {gpe}/mắt): {no_probe.to_dict()}")
    print(f"Interval v1_test : {df[df.v1_test].subject.nunique()} người")
    print(f"→ {out}  ({len(df)} ảnh)")
