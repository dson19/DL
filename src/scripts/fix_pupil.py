"""
Sửa tay pupil bằng elip: click ≥ 5 điểm trên mép pupil → fit elip → pupil = elip trừ iris UFPR.
Ghi vào segment_labels.pupil_overrides (CSV: stem, action, cx, cy, w, h, angle) ngay sau MỖI ảnh
→ tắt giữa chừng không mất. Xong thì chạy lại scripts/make_segment_labels.py để áp vào nhãn.

Hàng đợi (mặc định): các dòng có ghi `note` trong review/open_review.csv mà chưa có trong overrides.
  --all       mọi ảnh trong open_review.csv
  --stems     chỉ các ảnh này (vd --stems S5040L04 S5006L07 — dùng được cả cho ảnh lỗ kín)
  --redo      làm lại cả ảnh đã có trong overrides

Chuột: trái = thêm điểm · phải = xoá điểm cuối
Phím : enter = fit elip (xem trước, viền đỏ) · a = chấp nhận elip · k = giữ nhãn hiện tại
       u = dùng pupil U-Net (ảnh lỗ kín) · d = bỏ ảnh (drop) · r = xoá hết điểm · n = bỏ qua (không ghi gì) · q = thoát
Viền xanh lá = pupil hiện tại, vàng = iris UFPR, dấu + xanh dương = điểm đã click.
Muốn phóng to: dùng nút kính lúp trên thanh công cụ, xong bấm lại nút đó để quay về chế độ click.

Chạy: cd v2 && python scripts/fix_pupil.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # v2/ — chạy được cả khi chưa pip install -e

import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iris.config import load_config, resolve
from iris.data.preprocess import preprocess
from iris.data.segment_labels import load_ufpr_mask, pupil_from_ellipse
from iris.segment.model import PUPIL

HALF = 100                                           # nửa cạnh vùng zoom quanh pupil (px ảnh gốc)
COLS = ["stem", "action", "cx", "cy", "w", "h", "angle"]
HELP = "trái: thêm điểm · phải: xoá điểm · enter: fit · a: chấp nhận · k: giữ · u: U-Net · d: drop · r: xoá điểm · n: bỏ qua · q: thoát"


def contours(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [np.vstack([c[:, 0], c[:1, 0]]) for c in cnts]          # khép kín vòng


class Fixer:
    def __init__(self, cfg, stems, ov_path, info):
        self.cfg, self.stems, self.ov_path, self.info = cfg, stems, ov_path, info
        self.lab_dir = resolve(cfg["segment_labels"]["labels_dir"])
        md = pd.read_csv(resolve(cfg["data"]["metadata"]))
        self.paths = dict(zip(md.path.map(lambda p: Path(p).stem), md.path))
        self.ov = pd.read_csv(ov_path) if ov_path.exists() else pd.DataFrame(columns=COLS)

        for k in plt.rcParams:                       # tắt phím tắt mặc định của matplotlib (k, r, q... bị trùng)
            if k.startswith("keymap."):
                plt.rcParams[k] = []
        self.fig, self.ax = plt.subplots(figsize=(9, 9))
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.i = -1
        self.next()

    # ---------- chuyển ảnh / vẽ ----------
    def next(self):
        self.i += 1
        if self.i >= len(self.stems):
            print("Hết ảnh.")
            plt.close(self.fig)
            return
        s = self.stems[self.i]
        self.img = preprocess(self.paths[s], self.cfg)              # ảnh CLAHE — dễ nhìn mép pupil hơn ảnh gốc
        self.iris = load_ufpr_mask(s, self.cfg)
        self.pupil = cv2.imread(str(self.lab_dir / f"{s}.png"), cv2.IMREAD_GRAYSCALE) == PUPIL
        self.points, self.ellipse = [], None
        ref = self.pupil if self.pupil.any() else self.iris
        self.center = np.argwhere(ref).mean(0).astype(int)          # (y, x) tâm vùng zoom
        self.draw()

    def draw(self):
        ax = self.ax
        ax.clear()
        H, W = self.img.shape
        cy, cx = self.center
        y0, y1, x0, x1 = max(cy - HALF, 0), min(cy + HALF, H), max(cx - HALF, 0), min(cx + HALF, W)
        # extent = toạ độ ảnh gốc → e.xdata/e.ydata của click là toạ độ ảnh gốc luôn
        ax.imshow(self.img[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255, extent=(x0 - .5, x1 - .5, y1 - .5, y0 - .5))
        for c in contours(self.iris):
            ax.plot(c[:, 0], c[:, 1], color="yellow", lw=0.8)
        for c in contours(self.pupil):
            ax.plot(c[:, 0], c[:, 1], color="lime", lw=1)
        if self.ellipse is not None:
            for c in contours(pupil_from_ellipse(self.ellipse, self.iris)):
                ax.plot(c[:, 0], c[:, 1], color="red", lw=1.5)
        if self.points:
            p = np.array(self.points)
            ax.plot(p[:, 0], p[:, 1], "+", color="deepskyblue", ms=12, mew=2)
        ax.set_xlim(x0 - .5, x1 - .5)
        ax.set_ylim(y1 - .5, y0 - .5)
        s = self.stems[self.i]
        ax.set_title(f"[{self.i + 1}/{len(self.stems)}] {s}  {self.info.get(s, '')}  · {len(self.points)} điểm\n{HELP}",
                     fontsize=9)
        self.fig.canvas.draw_idle()

    # ---------- sự kiện ----------
    def on_click(self, e):
        mode = getattr(getattr(self.fig.canvas, "toolbar", None), "mode", "")
        if e.inaxes is not self.ax or getattr(mode, "value", mode):  # đang zoom/pan bằng thanh công cụ
            return
        if e.button == 1:
            self.points.append((e.xdata, e.ydata))
        elif e.button == 3 and self.points:
            self.points.pop()
        self.ellipse = None
        self.draw()

    def on_key(self, e):
        if self.i >= len(self.stems):
            return
        s = self.stems[self.i]
        if e.key == "enter":
            if len(self.points) < 5:
                print("Cần ≥ 5 điểm để fit elip.")
                return
            self.ellipse = cv2.fitEllipse(np.array(self.points, np.float32))
            self.draw()
        elif e.key == "a":
            if self.ellipse is None:
                print("Chưa fit — bấm enter trước.")
                return
            (cx, cy), (w, h), angle = self.ellipse
            self.save(s, "ellipse", cx, cy, w, h, angle)
            self.next()
        elif e.key == "k":
            self.save(s, "keep")
            self.next()
        elif e.key == "d":
            self.save(s, "drop")
            self.next()
        elif e.key == "u":
            self.save(s, "unet")
            self.next()
        elif e.key == "r":
            self.points, self.ellipse = [], None
            self.draw()
        elif e.key == "n":
            self.next()
        elif e.key == "q":
            plt.close(self.fig)

    def save(self, stem, action, cx=np.nan, cy=np.nan, w=np.nan, h=np.nan, angle=np.nan):
        row = pd.DataFrame([dict(zip(COLS, [stem, action, cx, cy, w, h, angle]))])
        rest = self.ov[self.ov.stem != stem]
        self.ov = row if rest.empty else pd.concat([rest, row], ignore_index=True)
        self.ov_path.parent.mkdir(parents=True, exist_ok=True)
        self.ov.to_csv(self.ov_path, index=False)
        print(f"{stem}: {action}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sửa tay pupil bằng elip")
    ap.add_argument("--all", action="store_true", help="mọi ảnh trong open_review.csv")
    ap.add_argument("--stems", nargs="+", help="chỉ các ảnh này")
    ap.add_argument("--redo", action="store_true", help="làm lại cả ảnh đã có trong overrides")
    args = ap.parse_args()

    cfg = load_config()
    lc = cfg["segment_labels"]
    review_csv = resolve(lc["labels_dir"]) / "review" / "open_review.csv"   # danh sách review (cột note); có thể không còn
    review = pd.read_csv(review_csv, keep_default_na=False) if review_csv.exists() else pd.DataFrame(columns=["stem", "note"])
    md = pd.read_csv(resolve(cfg["data"]["metadata"]))
    split = dict(zip(md.path.map(lambda p: Path(p).stem), md.split))

    if args.stems:
        stems = args.stems
    elif args.all:
        stems = review.stem.tolist()
    else:
        stems = review[review.note.str.strip() != ""].stem.tolist()

    ov_path = resolve(lc["pupil_overrides"])
    if not args.redo and ov_path.exists():
        done = set(pd.read_csv(ov_path).stem)
        stems = [s for s in stems if s not in done]
    if not stems:
        raise SystemExit("Không còn ảnh nào để sửa (dùng --stems <tên ảnh>, hoặc ghi `note` trong open_review.csv, hoặc --redo).")

    notes = dict(zip(review.stem, review.note))
    info = {s: split[s] + (f" · {notes[s]}" if notes.get(s) else "") for s in stems}
    print(f"{len(stems)} ảnh → {ov_path}")
    fixer = Fixer(cfg, stems, ov_path, info)    # PHẢI giữ biến: mpl_connect chỉ giữ tham chiếu yếu → mất object là mất click/phím
    plt.show()
