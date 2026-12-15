"""
Nhãn segmentation 3 lớp (0 nền, 1 iris, 2 pupil) từ mask UFPR — CASIA-Iris-Thousand S5000–S5049.

UFPR chỉ vẽ iris (255); pupil, lông mi, mí đều là 0 → pupil phải tự tách:
  - lỗ kín: pupil = lỗ đen lớn nhất bị iris bao quanh (GT người vẽ)
  - lỗ hở (mí/lông mi cắt vành iris → lỗ thông ra nền): pupil = U-Net cũ, chỉ trong vùng UFPR tô đen
  - sửa tay (scripts/fix_pupil.py → pupil_overrides.csv): elip / dùng U-Net / bỏ ảnh — ưu tiên hơn 2 nguồn trên
Iris luôn theo UFPR; lông mi/mí = nền.
Logic trên mảng + đọc 1 file; ghi hàng loạt ở scripts/make_segment_labels.py
"""

import cv2
import numpy as np
import pandas as pd

from iris.config import resolve
from iris.segment.model import BACKGROUND, IRIS, PUPIL


def load_ufpr_mask(stem, cfg) -> np.ndarray:
    """→ mask iris (bool H×W)."""
    p = resolve(cfg["segment_labels"]["ufpr_masks_dir"]) / f"{stem}.bmp"
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Không có mask UFPR {p}")
    return m > 127


def load_overrides(cfg) -> pd.DataFrame:
    """Sửa tay (scripts/fix_pupil.py) → DataFrame index stem, cột action (ellipse | unet | drop | keep) + cx, cy, w, h, angle.
    Rỗng nếu chưa có file."""
    p = resolve(cfg["segment_labels"]["pupil_overrides"])
    if not p.exists():
        return pd.DataFrame(columns=["action", "cx", "cy", "w", "h", "angle"], index=pd.Index([], name="stem"))
    return pd.read_csv(p).set_index("stem")


def pupil_source(iris, min_px, action=None) -> str:
    """Nguồn pupil của 1 ảnh: manual (elip sửa tay) · unet / drop (chỉ định tay) · hole (lỗ kín UFPR) · unet (lỗ hở).
    action: cột action trong pupil_overrides (None / keep = không sửa)."""
    if action == "ellipse":
        return "manual"
    if action in ("unet", "drop"):
        return action
    return "hole" if pupil_from_hole(iris, min_px) is not None else "unet"


def components(mask, connectivity):
    """Thành phần liên thông của mask → (labels, areas, touches_border); index theo nhãn, nhãn 0 (ngoài mask) có area 0."""
    _, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=connectivity)
    x, y, w, h, areas = stats.T
    H, W = mask.shape
    touches_border = (x == 0) | (y == 0) | (x + w == W) | (y + h == H)
    areas = areas.copy()
    areas[0] = 0
    return lab, areas, touches_border


def holes(fg):
    """Lỗ của fg = vùng không-fg KHÔNG chạm viền ảnh → (labels, hole_areas; 0 nếu không phải lỗ).
    Nền đếm 4-liên thông (fg coi là 8): vành hở chéo 1 px vẫn tính là kín, không rò ra ngoài."""
    lab, areas, border = components(~fg, connectivity=4)
    return lab, np.where(border, 0, areas)


def largest_component(mask) -> np.ndarray:
    lab, areas, _ = components(mask, connectivity=8)
    if areas.max() == 0:
        return np.zeros_like(mask)
    return lab == areas.argmax()


def convex_hull(mask) -> np.ndarray:
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(mask.shape, np.uint8)
    if cnts:
        cv2.fillPoly(out, [cv2.convexHull(np.vstack(cnts))], 1)
    return out.astype(bool)


def pupil_from_hole(iris, min_px) -> np.ndarray | None:
    """Lỗ lớn nhất trong vành iris UFPR; None nếu không có lỗ ≥ min_px (lỗ hở)."""
    lab, hole_areas = holes(iris)
    if hole_areas.max() < min_px:
        return None
    return lab == hole_areas.argmax()


def pupil_from_unet(prob, iris) -> np.ndarray:
    """prob: xác suất U-Net cũ (4×H×W) → pupil (bool H×W), không bao giờ đè lên iris UFPR.
    argmax đủ 4 lớp, giữ thành phần lớn nhất, rồi lấy bao lồi: lấp vết lõm ở đốm sáng trên mép và mép trên
    bị bóng mí/lông mi cắt nham nhở (pupil vốn lồi). Trên 744 ảnh lỗ kín, IoU so lỗ UFPR: 0.987 → 0.992,
    số ảnh < 0.9: 15 → 7 (closing không đáng kể). Hệ quả: sợi lông mi vắt ngang pupil thành pupil."""
    pupil = (prob.argmax(0) == PUPIL) & ~iris
    return convex_hull(largest_component(pupil)) & ~iris


def pupil_from_ellipse(ellipse, iris) -> np.ndarray:
    """Pupil sửa tay: elip ((cx, cy), (w, h), góc) — đúng định dạng cv2.fitEllipse — tô đặc, trừ iris UFPR."""
    out = np.zeros(iris.shape, np.uint8)
    cv2.ellipse(out, ellipse, 1, thickness=-1)
    return out.astype(bool) & ~iris


def make_label(iris, pupil) -> np.ndarray:
    """→ uint8 H×W: 0 nền, 1 iris, 2 pupil (pupil chỉ ở chỗ UFPR không phải iris)."""
    label = np.full(iris.shape, BACKGROUND, np.uint8)
    label[iris] = IRIS
    label[pupil & ~iris] = PUPIL
    return label


def iou(a, b) -> float:
    """IoU của 2 mask (0 nếu cả hai rỗng)."""
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0
