"""
Train embedder ArcFace trên dải normalized → runs/embed/<tên>/:
config.yaml, log.csv, best.pth (EER nhỏ nhất trên val), last.pth (train tiếp), metrics.json.

Chạy: cd v2 && python scripts/train_embedder.py                                     # base: MobileNetV3 grid OS32, 512 chiều
      python scripts/train_embedder.py --config configs/embed/mnv3_os16.yaml          # ablation
      python scripts/train_embedder.py --in-channels 2                                # thêm mask
      python scripts/train_embedder.py --seed 43                                      # seed khác
      python scripts/train_embedder.py --resume runs/embed/<tên> --epochs 60          # train tiếp
      python scripts/train_embedder.py --test ...                                     # chấm test, CHỈ cấu hình đã chốt
Thư mục run đã tồn tại → dừng, không ghi đè (trừ --resume).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # v2/ — chạy được cả khi chưa pip install -e

import argparse
import json
import random

import numpy as np
import torch

from iris.config import load_config, resolve, save_config
from iris.embedder.evaluate import METHODS, measure_speed, run_eval, summary
from iris.embedder.model import load_model
from iris.embedder.train import train


def run_name(ec, seed):
    # mốc so sánh là base cũ (cell_channels 64, embed_dim 256) → tên run cũ giữ nguyên
    name = f"{ec['backbone']}_os{ec['output_stride']}_{ec['in_channels']}ch"
    if ec["pool"] != "gap":
        name += f"_{ec['pool']}_rot{ec['augment']['circular_shift']}"
        if ec["cell_channels"] != 64:
            name += f"_ch{ec['cell_channels']}"
    if ec["augment"]["glasses_p"] > 0:
        name += f"_glasses{ec['augment']['glasses_p']}"
    if ec["embed_dim"] != 256:
        name += f"_d{ec['embed_dim']}"
    if ec["in_channels"] > 1 and ec["mask_init"] != "zero":
        name += f"_{ec['mask_init']}"
    if ec["min_valid"] != 0.4:
        name += f"_valid{ec['min_valid']}"
    if seed != 42:
        name += f"_s{seed}"
    return f"{name}_e{ec['train']['epochs']}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train embedder ArcFace")
    ap.add_argument("--config", default=None, help="file thí nghiệm ghi đè base.yaml, vd configs/embed/mnv3_os16.yaml")
    ap.add_argument("--name", default=None, help="tên run → runs/embed/<name>/")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--in-channels", type=int, choices=[1, 2], default=None, help="1: chỉ ảnh, 2: ảnh + mask")
    ap.add_argument("--mask-init", choices=["zero", "xavier"], default=None)
    ap.add_argument("--min-valid", type=float, default=None)
    ap.add_argument("--resume", default=None, help="thư mục run đã có → train tiếp từ last.pth tới --epochs")
    ap.add_argument("--resume-lr", type=float, default=None, help="lr đoạn train tiếp, mặc định lr × 0.1")
    ap.add_argument("--test", action="store_true", help="chấm cả Thousand test + Interval, kèm IrisCode và fusion — chỉ cho cấu hình đã chốt")
    args = ap.parse_args()

    if args.resume:
        run_dir = resolve(args.resume)
        cfg = load_config(run_dir / "config.yaml")             # đè lên base đúng config của run cũ
    else:
        cfg = load_config(args.config)
    ec = cfg["embedder"]
    seed = args.seed if args.seed is not None else cfg["seed"]
    cfg["seed"] = seed
    for key, val in (("in_channels", args.in_channels), ("mask_init", args.mask_init), ("min_valid", args.min_valid)):
        if val is not None:
            ec[key] = val
    if args.epochs:
        ec["train"]["epochs"] = args.epochs
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not args.resume:
        run_dir = resolve(ec["runs_dir"]) / (args.name or run_name(ec, seed))
        if run_dir.exists():
            sys.exit(f"{run_dir} đã tồn tại — đổi --name hoặc xoá thư mục cũ")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    save_config(cfg, run_dir)
    best, best_ep = train(cfg, run_dir, device, run_dir / "last.pth" if args.resume else None, args.resume_lr)

    model = load_model(ec, device, run_dir / "best.pth")
    names = ["val"] + (["thousand_test", "interval", "interval_v1"] if args.test else [])
    methods = METHODS if args.test else ("embedder",)
    rep, cal = run_eval(cfg, model, names, device, methods)
    metrics = {"best_epoch": int(best_ep), "n_params_M": sum(p.numel() for p in model.parameters()) / 1e6,
               "speed": measure_speed(model, cfg, device),
               "summary": {n: summary(rep["embedder"][n]) for n in names}, "report": rep["embedder"]}
    if args.test:
        metrics |= {"summary_all": {m: {n: summary(rep[m][n]) for n in names} for m in methods}, "report_all": rep, "calibration": cal}
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    print(f"\nbest epoch {best_ep} — val EER {best * 100:.2f}% | {metrics['n_params_M']:.1f}M tham số | {metrics['speed']}")
    for m in methods:
        for n in names:
            s = summary(rep[m][n])
            print(f"{m:9} {n:14} FNIR@FPIR1% {s['fnir@fpir1%'] * 100:5.2f}%  EER {s['eer'] * 100:.2f}%  Rank-1 {s['rank1'] * 100:.1f}%  "
                  f"TAR@FAR0.1% {s['tar@far0.1%'] * 100:.1f}%")
    print(f"→ {run_dir}")
