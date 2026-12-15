"""
Demo dòng lệnh (dự phòng khi không chạy được giao diện): dựng gallery từ Thousand test, nhận dạng 1 ảnh.

Chạy: cd v2 && python scripts/demo_cli.py build-gallery [--subjects 30]     # → demo/gallery_thousand_test.npz + configs/demo_samples.yaml
      python scripts/demo_cli.py identify <ảnh> [--gallery demo/...npz] [--save-overlay out.png]
      python scripts/demo_cli.py examples                                    # in vài ảnh thử (đúng người / người lạ)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # v2/ — chạy được cả khi chưa pip install -e

import argparse

import cv2

from iris.config import resolve
from iris.pipeline import DEMO_GALLERY, IrisSystem, build_demo_gallery, load_demo_info, pick_demo_samples, DEMO_SAMPLES

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Demo CLI: nhận dạng mống mắt 1:N tập mở")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-gallery", help="đăng ký N người của Thousand test")
    b.add_argument("--subjects", type=int, default=30)
    b.add_argument("--interval", type=int, default=0, help="số người Interval đăng ký thêm (camera khác; mặc định 0 — cần ảnh CASIA-Interval)")
    b.add_argument("--seed", type=int, default=0)
    i = sub.add_parser("identify", help="nhận dạng 1 ảnh")
    i.add_argument("image")
    i.add_argument("--gallery", default=DEMO_GALLERY)
    i.add_argument("--k", type=int, default=5)
    i.add_argument("--save-overlay", help="lưu ảnh có 2 đường tròn")
    e = sub.add_parser("examples", help="in đường dẫn ảnh thử")
    e.add_argument("--n", type=int, default=3)
    args = ap.parse_args()

    if args.cmd == "examples":
        info = load_demo_info()
        if info is None:
            raise SystemExit("chưa có gallery — chạy build-gallery trước")
        print("đúng người (nên ACCEPT):", *info["genuine"][:: max(1, len(info["genuine"]) // args.n)][: args.n], sep="\n  ")
        print("người lạ (nên REJECT):", *info["stranger_probes"][:: max(1, len(info["stranger_probes"]) // args.n)][: args.n], sep="\n  ")
        raise SystemExit

    system = IrisSystem()
    if args.cmd == "build-gallery":
        info = build_demo_gallery(system, args.subjects, args.seed, args.interval, progress=lambda f, m: print(f"\r{m}", end="", flush=True))
        cal = system.calibrate()
        print(f"\nđã đăng ký {len(system.identities())} danh tính / {len(system.ids)} ảnh · ngưỡng {"fusion" if system.fusion else "cosine"} {cal["threshold"]:.3f} "
              f"(FPIR {system.fpir:.0%}) → {resolve(DEMO_GALLERY)}")
        doc = pick_demo_samples(system, info, {"n_subjects": args.subjects, "n_interval": args.interval, "seed": args.seed}, args.seed)
        print(f"ảnh mẫu: {len(doc['samples'])} ảnh → {resolve(DEMO_SAMPLES)}")
    else:
        if not resolve(args.gallery).exists():
            raise SystemExit(f"không thấy {args.gallery} — chạy build-gallery trước")
        system.load(resolve(args.gallery))
        r = system.identify(args.image, args.k)
        if args.save_overlay and r.processed is not None:
            cv2.imwrite(args.save_overlay, r.processed.overlay[..., ::-1])
        print(f"quyết định: {'ACCEPT ' + r.identity if r.accepted else 'REJECT'}" + (f"  ({r.reason})" if r.reason else ""))
        print(f"điểm {r.score:.3f} / ngưỡng {r.threshold:.3f}")
        for n, (name, s) in enumerate(r.candidates, 1):
            print(f"  {n}. {name:12} {s:7.3f}")
        print("ms: " + ", ".join(f"{k} {v:.0f}" for k, v in r.ms.items()))
