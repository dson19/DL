"""
Segment (model `segmentation`) + fit 2 đường tròn + rubber sheet cho ảnh Thousand trong metadata (mặc định; --dataset all: cả Interval)
→ <processed_dir>/<stem>.npz:
  ok                      qua QC hay không (False → không có ảnh normalized, FTE)
  img256/noise256         rubber sheet 64×256 (IrisCode)        img512/noise512   64×512 (embedder)
  pupil, iris             đường tròn (cx, cy, r) — px ảnh gốc
  fail                    lý do QC trượt ("" nếu ok)            res_pupil, res_iris, ratio, offset, spill, valid — số liệu fit
+ <processed_dir>/report.csv: 1 dòng / ảnh (các số liệu trên + dataset, split) — để thống kê FTE, tìm ảnh lỗi.

Ảnh đã có file thì bỏ qua (--overwrite để làm lại). Đổi model / tham số fit → đổi processed_dir, đừng ghi đè lẫn lộn.

Chạy: cd src && python scripts/normalize_all.py                         # 20k ảnh Thousand (~10–15 phút trên GPU)
      python scripts/normalize_all.py --limit 50                        # thử nhanh
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # v2/ — chạy được cả khi chưa pip install -e

import argparse

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from iris.config import load_config, resolve
from iris.data.preprocess import clahe, read_gray
from iris.normalize import normalize
from iris.segment.model import load_model, predict

REPORT_KEYS = ["ok", "fail", "res_pupil", "res_iris", "ratio", "offset", "spill", "valid"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Segment + fit + rubber sheet → processed_dir/<stem>.npz")
    ap.add_argument("--config", help="file thí nghiệm ghi đè base.yaml")
    ap.add_argument("--dataset", choices=["thousand", "interval", "all"], default="thousand",
                    help="dataset cần normalize (mặc định thousand — repo DL chỉ dùng Thousand; all: cả Interval nếu có ảnh)")
    ap.add_argument("--limit", type=int, help="chỉ làm N ảnh đầu (thử nhanh)")
    ap.add_argument("--overwrite", action="store_true", help="làm lại cả ảnh đã có file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = resolve(cfg["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    md = pd.read_csv(resolve(cfg["data"]["metadata"]))
    if args.dataset != "all":
        md = md[md.dataset == args.dataset]
    if args.limit:
        md = md.head(args.limit)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(cfg["segmentation"], device)

    rows = []
    for p, ds, split in tqdm(zip(md.path, md.dataset, md.split), total=len(md)):
        stem = Path(p).stem
        f = out_dir / f"{stem}.npz"
        if f.exists() and not args.overwrite:
            continue
        raw = read_gray(p)
        cls = predict(model, clahe(raw, cfg), cfg["segmentation"]).argmax(0).astype(np.uint8)
        r = normalize(raw, cls, cfg)
        r["fail"] = r["fail"] or ""
        np.savez_compressed(f, **r)

        row = {"stem": stem, "dataset": ds, "split": split, **{k: r.get(k, np.nan) for k in REPORT_KEYS}}
        for k in ("pupil", "iris"):
            row.update(dict(zip([f"{k}_x", f"{k}_y", f"{k}_r"], r.get(k, [np.nan] * 3))))
        rows.append(row)

    if not rows:
        raise SystemExit(f"Không có ảnh mới — mọi file đã có trong {out_dir} (--overwrite để làm lại).")
    report_path = out_dir / "report.csv"
    new = pd.DataFrame(rows)
    if report_path.exists():                                   # gộp với lần chạy trước, ảnh làm lại thì lấy bản mới
        new = pd.concat([pd.read_csv(report_path).fillna({"fail": ""}), new]).drop_duplicates("stem", keep="last")
    new.to_csv(report_path, index=False)

    done = pd.DataFrame(rows)
    print(f"xong {len(done)} ảnh mới → {out_dir}")
    for ds, g in done.groupby("dataset"):
        fails = g[~g.ok.astype(bool)].fail.value_counts().to_dict()
        print(f"  {ds}: {len(g)} ảnh · FTE {(~g.ok.astype(bool)).mean() * 100:.2f}% {fails}")
