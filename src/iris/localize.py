"""
Bước 3 — Localization: mask 3 lớp (0 nền, 1 iris, 2 pupil) → 2 đường tròn (pupil, iris) + QC.
Dùng CHUNG cho nhãn và dự đoán của model → đo sai số tâm / bán kính trên cùng một thước.

Pupil: điểm biên pupil có hàng xóm là iris (bỏ đoạn biên giáp mí / lông mi) → Kåsa + loại ngoại lai.
Iris : tia từ tâm pupil, chỉ 2 cung ngang ±arc_deg (trái, phải — trên / dưới hay bị mí, lông mi che); mỗi tia lấy
       điểm iris xa nhất → loại ngoại lai (MAD) từng bên → median mỗi bên = 2 đầu dây cung → tâm iris = hình chiếu
       tâm pupil lên trung trực của dây, r = median khoảng cách tới tâm. Vì vậy tâm iris theo tâm pupil dọc trung trực.
"""

import cv2
import numpy as np

from iris.segment.model import IRIS, PUPIL

K3 = np.ones((3, 3), np.uint8)


def largest_component(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, bool)
    return lab == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()


def kasa(pts):
    # x² + y² = 2a·x + 2b·y + c (bình phương tối thiểu tuyến tính) → tâm (a, b), r = √(c + a² + b²)
    x, y = pts[:, 0], pts[:, 1]
    (a2, b2, c), *_ = np.linalg.lstsq(np.c_[x, y, np.ones_like(x)], x**2 + y**2, rcond=None)
    a, b = a2 / 2, b2 / 2
    return np.array([a, b, np.sqrt(max(c + a * a + b * b, 0))])


def circle_residual(circle, pts):
    return np.abs(np.hypot(pts[:, 0] - circle[0], pts[:, 1] - circle[1]) - circle[2])


def robust_circle(pts, mad_k, iters=3):
    # Kåsa → bỏ điểm có residual > mad_k × 1.4826 × median(residual) (tối thiểu 1 px) → fit lại
    keep = np.ones(len(pts), bool)
    for _ in range(iters):
        circle = kasa(pts[keep])
        res = circle_residual(circle, pts)
        keep = res <= max(mad_k * 1.4826 * np.median(res[keep]), 1.0)
    circle = kasa(pts[keep])
    return circle, circle_residual(circle, pts[keep]).mean(), keep


def mad_keep(r, mad_k):
    med = np.median(r)
    return np.abs(r - med) <= max(mad_k * 1.4826 * np.median(np.abs(r - med)), 2.0)


def pupil_points(pupil, iris):
    # biên pupil (pixel pupil có hàng xóm 3×3 không phải pupil) mà sát iris → (x, y)
    edge = pupil & ~cv2.erode(pupil.astype(np.uint8), K3).astype(bool)
    near_iris = cv2.dilate(iris.astype(np.uint8), K3).astype(bool)
    return np.argwhere(edge & near_iris)[:, ::-1].astype(np.float64)


def iris_points(iris, center, fc):
    # tia từ `center` trên 2 cung ngang; mỗi tia: điểm iris xa nhất (biên ngoài) → (x, y) và bên (0 phải, 1 trái)
    h, w = iris.shape
    arc = fc["arc_deg"]
    deg = np.r_[np.arange(-arc, arc + 1), np.arange(180 - arc, 180 + arc + 1)]
    side = np.r_[np.zeros(2 * arc + 1, int), np.ones(2 * arc + 1, int)]
    th = np.deg2rad(deg)[:, None]
    r = np.arange(fc["ray_step"], np.hypot(h, w), fc["ray_step"])[None]
    X, Y = center[0] + r * np.cos(th), center[1] + r * np.sin(th)
    xi, yi = np.rint(X).astype(int), np.rint(Y).astype(int)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    lab = np.zeros(xi.shape, bool)
    lab[inside] = iris[yi[inside], xi[inside]]
    has = lab.any(1)
    last = lab.shape[1] - 1 - lab[:, ::-1].argmax(1)                # chỉ số mẫu iris xa nhất trên mỗi tia
    rows = np.arange(len(th))
    xl, yl = xi[rows, last], yi[rows, last]
    border = (xl == 0) | (xl == w - 1) | (yl == 0) | (yl == h - 1)  # iris chạm mép ảnh → biên thật nằm ngoài, bỏ
    ok = has & ~border
    rr = r[0, last] + fc["ray_step"] / 2                            # biên = giữa mẫu iris cuối và mẫu kế tiếp
    pts = np.c_[center[0] + rr * np.cos(th[:, 0]), center[1] + rr * np.sin(th[:, 0])]
    return pts[ok], rr[ok], side[ok]


def bisector_circle(pts, side, pupil):
    # tâm đường tròn luôn nằm trên trung trực của dây cung → chỉ cần thêm tâm pupil để chốt vị trí dọc trung trực
    R, L = np.median(pts[side == 0], 0), np.median(pts[side == 1], 0)
    M, u = (L + R) / 2, (R - L) / np.linalg.norm(R - L)
    n = np.array([-u[1], u[0]])                                     # hướng trung trực
    c = M + np.dot(pupil[:2] - M, n) * n
    d = np.hypot(*(pts - c).T)
    r = np.median(d)
    return np.array([*c, r]), np.abs(d - r).mean()


def spill_ratio(iris, circle):
    # tỉ lệ pixel iris nằm ngoài vòng iris — mí chỉ cắt biên vào trong, nên mask lòi ra ngoài mới là dấu hiệu lỗi
    y, x = np.nonzero(iris)
    return (np.hypot(x - circle[0], y - circle[1]) > circle[2]).mean()


def fit_circles(cls, cfg):
    """cls: mask H×W (0/1/2) → dict: pupil, iris = (cx, cy, r) | None; residual, số điểm; fail = lý do QC hoặc None."""
    fc, qc = cfg["fit"], cfg["qc"]
    out = {"pupil": None, "iris": None, "fail": None}
    pupil, iris = largest_component(cls == PUPIL), largest_component(cls == IRIS)
    if not pupil.any() or not iris.any():
        out["fail"] = "no_pupil" if not pupil.any() else "no_iris"
        return out

    pts = pupil_points(pupil, iris)
    out["n_pupil"] = len(pts)
    if len(pts) < fc["min_points"]:
        out["fail"] = "pupil_points"
        return out
    pc, out["res_pupil"], pkeep = robust_circle(pts, fc["mad_k"])
    out["pupil_pts"], out["pupil_keep"] = pts, pkeep                # điểm + cờ giữ lại — để vẽ minh hoạ (demo)
    pc[2] += 0.5                                                    # điểm = TÂM pixel biên (phía trong) → biên thật xa hơn ½ px
    out["pupil"] = pc

    ipts, rr, side = iris_points(iris, pc[:2], fc)
    keep = np.zeros(len(rr), bool)
    for s in (0, 1):                                                # loại ngoại lai riêng từng cung
        m = side == s
        if m.any():
            keep[m] = mad_keep(rr[m], fc["mad_k"])
    out["iris_pts"], out["iris_side"], out["iris_keep"] = ipts, side, keep
    out["n_right"], out["n_left"] = int((keep & (side == 0)).sum()), int((keep & (side == 1)).sum())
    if min(out["n_right"], out["n_left"]) < fc["min_arc_points"]:
        out["fail"] = "iris_arc"
        return out
    ic, out["res_iris"] = bisector_circle(ipts[keep], side[keep], pc)   # res_iris chỉ để theo dõi, không vào QC
    out["iris"] = ic

    out["ratio"] = pc[2] / ic[2]
    out["offset"] = np.hypot(*(pc[:2] - ic[:2])) / ic[2]
    out["spill"] = spill_ratio(iris, ic)
    if out["res_pupil"] > qc["max_residual_px"]:
        out["fail"] = "residual"
    elif not qc["ratio_min"] <= out["ratio"] <= qc["ratio_max"]:
        out["fail"] = "ratio"
    elif out["offset"] > qc["max_center_offset"]:
        out["fail"] = "offset"
    elif out["spill"] > qc["max_spill"]:
        out["fail"] = "spill"
    return out
