"""
Train model segment 3 lớp (nền / iris / pupil) trên nhãn UFPR → runs/seg/<tên>/:
config.yaml, log.csv, best.pth (chọn theo score trên val), metrics.json + test_per_image.csv (chấm test bằng best.pth).

Chạy: cd v2 && python scripts/train_segmentation.py                          # base: UNet++ mbv2 → UnetPlusPlus_mobilenet_v2_e30
      python scripts/train_segmentation.py --config configs/seg/unetpp_r34.yaml # → UnetPlusPlus_resnet34_e30
      python scripts/train_segmentation.py --name thu_lr1e-4                    # tên tuỳ chọn
Thư mục run đã tồn tại → dừng, không ghi đè.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # v2/ — chạy được cả khi chưa pip install -e

import argparse
import json
import random

import numpy as np
import pandas as pd
import torch

from iris.config import load_config, resolve, save_config
from iris.segment.model import build_model
from iris.segment.train import evaluate, make_loader, make_loss_fn, per_image_iou, train

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train segmentation 3 lớp")
    ap.add_argument("--config", default=None, help="file thí nghiệm ghi đè base.yaml, vd configs/seg/unetpp_r34.yaml")
    ap.add_argument("--name", default=None, help="tên run → runs/seg/<name>/; mặc định <arch>_<encoder>_e<epochs>")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seg = cfg["segmentation"]
    name = args.name or f"{seg['arch']}_{seg['encoder_name']}_e{seg['train']['epochs']}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = resolve(seg["runs_dir"]) / name

    if run_dir.exists():                                          
        sys.exit(f"{run_dir} đã tồn tại — đổi --name hoặc xoá thư mục cũ")

    seed = cfg["seed"]
    random.seed(seed)                                             
    np.random.seed(seed)                                          
    torch.manual_seed(seed)                                       

    save_config(cfg, run_dir)
    best, best_ep = train(cfg, run_dir, device)

    model = build_model(seg).to(device)                           # encoder_weights=None — trọng số lấy từ checkpoint
    model.load_state_dict(torch.load(run_dir / "best.pth", map_location=device))
    test_loader = make_loader(cfg, "test", train=False)
    test = evaluate(model, make_loss_fn(seg["train"]), test_loader, device)
    test["loss"] = test.pop("val_loss")                           
    per_img = per_image_iou(model, test_loader, device)
    per_img.to_csv(run_dir / "test_per_image.csv", index=False)

    log = pd.read_csv(run_dir / "log.csv")
    val = log.loc[log.epoch == best_ep, ["val_loss", "iou_iris", "iou_pupil", "miou", "score"]].iloc[0]
    metrics = {
        "best_epoch": int(best_ep),
        "val": {k: float(v) for k, v in val.items()},
        "test": {k: float(v) for k, v in test.items()},
        "test_per_image": {c: {"mean": float(per_img[c].mean()), "median": float(per_img[c].median()),
                               "min": float(per_img[c].min()), "n_below_0.9": int((per_img[c] < 0.9).sum())}
                           for c in ("iou_iris", "iou_pupil")},
    }
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nbest epoch {best_ep} — val score {best:.4f}")
    print(f"test: IoU iris {test['iou_iris']:.4f}  pupil {test['iou_pupil']:.4f}  mIoU {test['miou']:.4f}")
    for c in ("iou_iris", "iou_pupil"):
        s = metrics["test_per_image"][c]
        print(f"  từng ảnh {c}: median {s['median']:.4f}  min {s['min']:.4f}  < 0.9: {s['n_below_0.9']}/{len(per_img)}")
    print(f"→ {run_dir}")
