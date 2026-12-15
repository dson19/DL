"""
Đánh giá bước 3 (localization) trên ảnh có nhãn: fit trên DỰ ĐOÁN của model vs fit trên NHÃN (cùng hàm fit_circles)
→ sai số tâm (px), sai số bán kính (px, có dấu: + = dự đoán to hơn), FTE (QC trượt) — pupil và iris.
Ghi <thư mục checkpoint>/fit_eval_<split>.csv (1 dòng / ảnh) và in bảng tóm tắt.

Chạy: cd v2 && python scripts/eval_fit.py                    # model trong base.yaml, split test
      python scripts/eval_fit.py --config configs/seg/unetpp_r34.yaml --split val
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # v2/ — chạy được cả khi chưa pip install -e

import argparse

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from iris.config import load_config, resolve
from iris.data.preprocess import clahe, read_gray
from iris.localize import fit_circles
from iris.segment.dataset import SegDataset
from iris.segment.model import load_model, predict


def summary(d, label):
    ok = d.ok_gt & d.ok_pred
    out = {"tập": label, "n": len(d), "FTE nhãn %": (~d.ok_gt).mean() * 100, "FTE dự đoán %": (~d.ok_pred).mean() * 100}
    for k in ("pupil", "iris"):
        c, r = d.loc[ok, f"{k}_center"], d.loc[ok, f"{k}_dr"]
        out |= {f"{k} tâm median": c.median(), f"{k} tâm p95": c.quantile(.95),
                f"{k} Δr mean": r.mean(), f"{k} |Δr| median": r.abs().median(), f"{k} |Δr| p95": r.abs().quantile(.95)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sai số fit (dự đoán vs nhãn)")
    ap.add_argument("--config", help="file thí nghiệm ghi đè base.yaml")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(cfg["segmentation"], device)
    ds = SegDataset(cfg, args.split)                                # chỉ dùng danh sách stem / path / thư mục nhãn

    rows = []
    for stem, path in tqdm(list(zip(ds.stems, ds.paths))):
        gt = cv2.imread(str(ds.labels_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        pred = predict(model, clahe(read_gray(path), cfg), cfg["segmentation"]).argmax(0).astype(np.uint8)
        fg, fp = fit_circles(gt, cfg), fit_circles(pred, cfg)
        row = {"stem": stem, "ok_gt": fg["fail"] is None, "ok_pred": fp["fail"] is None,
               "fail_gt": fg["fail"] or "", "fail_pred": fp["fail"] or ""}
        for k in ("pupil", "iris"):
            if fg[k] is not None and fp[k] is not None:
                row[f"{k}_center"] = np.hypot(*(fp[k][:2] - fg[k][:2]))
                row[f"{k}_dr"] = fp[k][2] - fg[k][2]
                row[f"{k}_r_gt"] = fg[k][2]
        rows.append(row)
    df = pd.DataFrame(rows)
    df["subject"] = df.stem.str[:5]

    out = resolve(cfg["segmentation"]["checkpoint"]).parent / f"fit_eval_{args.split}.csv"
    df.to_csv(out, index=False)
    print(f"→ {out}")
    pd.set_option("display.width", 250)
    print(pd.DataFrame([summary(df, args.split)]).round(2).T.to_string(header=False))
    bad = df[~df.ok_pred | (df.iris_center > 3) | (df.iris_dr.abs() > 3)]
    if len(bad):
        print(f"\nảnh trượt QC hoặc lệch iris > 3 px ({len(bad)}):")
        print(bad[["stem", "fail_gt", "fail_pred", "pupil_center", "pupil_dr", "iris_center", "iris_dr"]].round(2).to_string(index=False))
