"""
Sinh nhãn 3 lớp cho 1000 ảnh UFPR → <labels_dir>/<stem>.png (0 nền, 1 iris, 2 pupil). Không có manifest:
split tra metadata.csv theo tên file; ảnh bị bỏ (drop) thì KHÔNG có file .png → Dataset chỉ cần lấy mọi .png.

Pupil (iris/data/segment_labels.py: pupil_source): sửa tay (pupil_overrides.csv) > lỗ kín UFPR > U-Net cũ (lỗ hở).
U-Net cũ chạy cho CẢ ảnh lỗ kín → in IoU U-Net vs lỗ UFPR (người vẽ) = ước lượng chất lượng pupil ở ảnh lỗ hở.

Chạy: cd v2 && python scripts/make_segment_labels.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # v2/ — chạy được cả khi chưa pip install -e

import cv2
import pandas as pd
import torch
from tqdm import tqdm

from iris.config import load_config, resolve
from iris.data.preprocess import preprocess
from iris.data.segment_labels import (iou, load_overrides, load_ufpr_mask, make_label, pupil_from_ellipse,
                                      pupil_from_hole, pupil_from_unet, pupil_source)
from iris.segment.model import load_model, predict


if __name__ == "__main__":
    cfg = load_config()
    lc = cfg["segment_labels"]
    out_dir = resolve(lc["labels_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    md = pd.read_csv(resolve(cfg["data"]["metadata"]))
    md = md.set_index(md.path.map(lambda p: Path(p).stem))   # tên file → dòng metadata
    assert md.index.is_unique, "trùng tên file giữa các dataset"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(cfg["old_unet"], device)
    overrides = load_overrides(cfg)

    stems = sorted(p.stem for p in resolve(lc["ufpr_masks_dir"]).glob("*.bmp"))
    rows = []                                                 # chỉ để in thống kê, không lưu
    for stem in tqdm(stems):
        meta = md.loc[stem]
        iris = load_ufpr_mask(stem, cfg)
        source = pupil_source(iris, lc["min_pupil_px"], overrides.action.get(stem))
        out = out_dir / f"{stem}.png"
        row = {"split": meta.split, "pupil_source": source}
        if source == "drop":
            out.unlink(missing_ok=True)                       # bỏ ảnh: không có nhãn
            rows.append(row)
            continue

        img = preprocess(meta.path, cfg)
        assert iris.shape == img.shape, f"{stem}: mask {iris.shape} ≠ ảnh {img.shape}"
        p_unet = pupil_from_unet(predict(model, img, cfg["old_unet"]), iris)
        p_hole = pupil_from_hole(iris, lc["min_pupil_px"])
        if source == "manual":
            o = overrides.loc[stem]
            pupil = pupil_from_ellipse(((o.cx, o.cy), (o.w, o.h), o.angle), iris)
        else:
            pupil = p_hole if source == "hole" else p_unet

        cv2.imwrite(str(out), make_label(iris, pupil))       # PNG xám 0/1/2 (nhìn đen — muốn xem thì nhân lên lúc hiển thị)
        row["unet_empty"] = not p_unet.any()
        if source == "hole":
            row["unet_vs_hole_iou"] = iou(p_unet, p_hole)
        rows.append(row)

    st = pd.DataFrame(rows)
    print(pd.crosstab(st.split, st.pupil_source, margins=True))
    closed = st[st.pupil_source == "hole"]
    print(f"\nIoU pupil U-Net cũ vs lỗ UFPR ({len(closed)} ảnh lỗ kín):")
    print(closed.unet_vs_hole_iou.agg(["mean", "median", "min"]).round(3).to_string())
    print(f"Ảnh lỗ hở mà U-Net không ra pupil: {int(((st.pupil_source == 'unet') & (st.unet_empty == True)).sum())}")
    print(f"→ {out_dir}  ({len(list(out_dir.glob('*.png')))} nhãn)")
