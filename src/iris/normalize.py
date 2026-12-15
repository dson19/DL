"""
Bước 4 — Normalization: Daugman rubber sheet giữa 2 đường tròn (pupil, iris — KHÔNG đồng tâm) + noise mask.

Cột θ: điểm biên lấy từ tâm của CHÍNH đường tròn đó (như v2); hàng t ∈ [0, 1]: nội suy tuyến tính biên pupil → biên iris.
Noise = điểm lấy mẫu không phải iris (theo mask segment) | nằm ngoài ảnh | ≥ specular_threshold (đốm phản xạ).
Đầu ra (.npz): img256/noise256 → IrisCode, img512/noise512 → embedder, kèm pupil, iris, ok.
"""

import cv2
import numpy as np

from iris.localize import fit_circles
from iris.segment.model import IRIS


def sample_grid(pupil, iris, width, height):
    """Toạ độ ảnh gốc (X, Y: height×width) của từng ô dải normalized — dùng cả để vẽ lưới lấy mẫu."""
    th = np.linspace(0, 2 * np.pi, width, endpoint=False)[None]
    t = np.linspace(0, 1, height)[:, None]
    xp, yp = pupil[0] + pupil[2] * np.cos(th), pupil[1] + pupil[2] * np.sin(th)
    xi, yi = iris[0] + iris[2] * np.cos(th), iris[1] + iris[2] * np.sin(th)
    return ((1 - t) * xp + t * xi).astype(np.float32), ((1 - t) * yp + t * yi).astype(np.float32)


def rubber_sheet(img, cls, pupil, iris, width, height, specular):
    X, Y = sample_grid(pupil, iris, width, height)
    norm = cv2.remap(img, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    lab = cv2.remap(cls, X, Y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    outside = (X < 0) | (Y < 0) | (X > img.shape[1] - 1) | (Y > img.shape[0] - 1)
    return norm, (lab != IRIS) | outside | (norm >= specular)


def normalize(img, cls, cfg, fit=None):
    """img: ảnh GỐC (uint8, H×W), cls: mask 3 lớp cùng cỡ → dict để lưu .npz.
    ok=False khi fit / QC trượt (fail = lý do) — khi đó không có ảnh normalized.
    fit: kết quả fit_circles đã tính sẵn (demo cần các số liệu trung gian); None = tự tính."""
    f = fit_circles(cls, cfg) if fit is None else fit
    out = {"ok": False, "fail": f["fail"]}
    for k in ("pupil", "iris"):
        if f[k] is not None:
            out[k] = f[k].astype(np.float32)                        # (cx, cy, r)
    for k in ("res_pupil", "res_iris", "ratio", "offset", "spill"):
        if k in f:
            out[k] = np.float32(f[k])
    if f["fail"] is not None:
        return out

    nc = cfg["normalize"]
    for w in nc["widths"]:
        out[f"img{w}"], out[f"noise{w}"] = rubber_sheet(img, cls, f["pupil"], f["iris"], w, nc["height"],
                                                        cfg["preprocess"]["specular_threshold"])
    out["valid"] = np.float32(1 - out[f"noise{max(nc['widths'])}"].mean())
    if out["valid"] < cfg["qc"]["min_valid_iris"]:
        out["fail"] = "valid"
        return out
    out["ok"] = True
    return out
