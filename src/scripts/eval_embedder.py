"""
Chấm một run embedder đã train (không train lại): embedder, IrisCode, fusion trên val + các tập test.
Ngưỡng, số bit tham chiếu IrisCode, thống kê z của fusion đều lấy từ Thousand val rồi giữ nguyên cho tập khác.
→ <run>/eval.json (summary + report đầy đủ + calibration).

Chạy: cd v2 && python scripts/eval_embedder.py runs/embed/<tên>                       # val + Thousand test + Interval
      python scripts/eval_embedder.py runs/embed/<tên> --sets val --methods embedder fusion
Test chỉ nên chấm MỘT lần cho cấu hình đã chốt — mọi lựa chọn cấu hình dựa trên val.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # v2/ — chạy được cả khi chưa pip install -e

import argparse
import json

import torch

from iris.config import load_config, resolve
from iris.embedder.evaluate import METHODS, SETS, run_eval, summary
from iris.embedder.model import load_model

PROTOCOL = ("split", "harness", "eval")                    # gallery / người lạ / so khớp

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Chấm run embedder: embedder / IrisCode / fusion")
    ap.add_argument("run", help="thư mục run, vd runs/embed/<tên>")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--out", default="eval.json")
    args = ap.parse_args()

    run_dir = resolve(args.run)
    cfg = load_config(run_dir / "config.yaml")                  # đè lên base đúng config của run (kể cả khối iriscode / fusion hiện tại)
    base = load_config()
    for k in PROTOCOL:                                          # giao thức chấm luôn theo base hiện tại, không theo lúc train
        cfg[k] = base[k]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(cfg["embedder"], device, run_dir / "best.pth")
    names = ["val"] + [n for n in args.sets if n != "val"]
    rep, cal = run_eval(cfg, model, names, device, tuple(args.methods))
    out = {"summary": {m: {n: summary(rep[m][n]) for n in names} for m in args.methods}, "report": rep, "calibration": cal}
    with open(run_dir / args.out, "w") as f:
        json.dump(out, f, indent=2, default=float)
    for m in args.methods:
        for n in names:
            s = out["summary"][m][n]
            extra = (f"  | ngưỡng val: FNIR {s['fnir@fpir1% (ngưỡng val)'] * 100:5.2f}%, FPIR thật {s['fpir thật (ngưỡng val)'] * 100:4.2f}%"
                     if "fpir thật (ngưỡng val)" in s else "")
            extra += (f"  | hiệu chỉnh gallery: FNIR {s['fnir@fpir1% (hiệu chỉnh gallery)'] * 100:5.2f}%, FPIR thật {s['fpir thật (hiệu chỉnh gallery)'] * 100:4.2f}%"
                      if "fpir thật (hiệu chỉnh gallery)" in s else "")
            print(f"{m:9} {n:14} FNIR@FPIR1% {s['fnir@fpir1%'] * 100:5.2f}%  EER {s['eer'] * 100:.2f}%  Rank-1 {s['rank1'] * 100:5.2f}%  "
                  f"TAR@FAR0.01% {s['tar@far0.01%'] * 100:5.2f}%  FTE {s['fte'] * 100:.2f}%" + extra)
    print(f"→ {run_dir / args.out}")
