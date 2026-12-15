"""Hình minh hoạ từng bước của pipeline (demo): mọi hàm nhận số liệu từ iris.pipeline.Processed / Template, trả ảnh RGB uint8."""

import cv2
import numpy as np

from iris.normalize import sample_grid

W, H = 480, 400                                  # khung chung cho ảnh mắt → các hình cùng cỡ
GREEN, RED, CYAN, YELLOW, ORANGE = (0, 220, 0), (255, 50, 50), (0, 200, 255), (255, 230, 0), (255, 140, 0)


def rgb(g):
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB) if g.ndim == 2 else g


def canvas(img, size=(W, H)):
    """Đặt ảnh vào khung size, giữ tỉ lệ, nền xám."""
    s = min(size[0] / img.shape[1], size[1] / img.shape[0])
    im = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_LINEAR)
    out = np.full((size[1], size[0], 3), 40, np.uint8)
    y, x = (size[1] - im.shape[0]) // 2, (size[0] - im.shape[1]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = rgb(im)
    return out


def crop_iris(img, p, margin=1.4):
    """Cắt quanh vòng iris (nếu có) → (ảnh cắt, x0, y0); không có vòng thì cả ảnh."""
    if p.iris is None:
        return img, 0, 0
    cx, cy, r = p.iris
    x0, y0 = max(int(cx - margin * r), 0), max(int(cy - margin * r), 0)
    x1, y1 = min(int(cx + margin * r), img.shape[1]), min(int(cy + margin * r), img.shape[0])
    return img[y0:y1, x0:x1], x0, y0


def _pt(x, y, s=16):
    return round(float(x) * s), round(float(y) * s)


def _circle(img, c, col, x0, y0, k, th=1):
    cv2.circle(img, _pt((c[0] - x0) * k, (c[1] - y0) * k), round(float(c[2]) * k * 16), col, th, cv2.LINE_AA, 4)


def _cross(img, c, col, x0, y0, k, n=7):
    x, y = (c[0] - x0) * k, (c[1] - y0) * k
    cv2.line(img, _pt(x - n, y), _pt(x + n, y), col, 1, cv2.LINE_AA, 4)
    cv2.line(img, _pt(x, y - n), _pt(x, y + n), col, 1, cv2.LINE_AA, 4)


def eye_canvas(img, p, draw=None):
    """Cắt quanh iris, phóng vào khung chuẩn, rồi gọi draw(ảnh, x0, y0, k) để vẽ chồng (toạ độ ảnh gốc → khung nhờ k)."""
    cr, x0, y0 = crop_iris(img, p)
    s = min(W / cr.shape[1], H / cr.shape[0])
    c = canvas(cr)
    ox, oy = (W - cr.shape[1] * s) / 2 / s, (H - cr.shape[0] * s) / 2 / s     # lệch của ảnh trong khung (đơn vị ảnh cắt)
    if draw:
        draw(c, x0 - ox, y0 - oy, s)
    return c


def seg_overlay(p, alpha=0.45):
    """Mask 3 lớp tô lên ảnh gốc: iris xanh lá, pupil đỏ."""
    out = rgb(p.gray).astype(np.float32)
    for lab, col in ((1, GREEN), (2, RED)):
        m = p.cls == lab
        out[m] = (1 - alpha) * out[m] + alpha * np.array(col)
    return canvas(out.astype(np.uint8))


def class_map(p):
    """Mask thô: nền đen, iris xám, pupil trắng."""
    return canvas(np.array([0, 128, 255], np.uint8)[p.cls])


def fit_view(p):
    """Điểm biên dùng để fit (giữ = xanh lá / cyan, ngoại lai = cam), 2 vòng đã fit, tâm."""
    f = p.fit
    def draw(c, x0, y0, k):
        if "pupil_pts" in f:
            for (x, y), keep in zip(f["pupil_pts"], f["pupil_keep"]):
                cv2.circle(c, _pt((x - x0) * k, (y - y0) * k), 16 * 3, GREEN if keep else ORANGE, -1, cv2.LINE_AA, 4)
        if "iris_pts" in f:
            for (x, y), keep in zip(f["iris_pts"], f["iris_keep"]):
                cv2.circle(c, _pt((x - x0) * k, (y - y0) * k), 16 * 3, CYAN if keep else ORANGE, -1, cv2.LINE_AA, 4)
        for circ, col in ((p.pupil, GREEN), (p.iris, RED)):
            if circ is not None:
                _circle(c, circ, col, x0, y0, k, 2)
                _cross(c, circ, col, x0, y0, k)
    return eye_canvas(p.enh, p, draw)


def grid_view(p, n_theta=48, n_rad=5):
    """Lưới lấy mẫu rubber sheet vẽ lên mắt: các vòng nội suy pupil → iris và tia theo θ."""
    X, Y = sample_grid(p.pupil, p.iris, n_theta, n_rad)
    def draw(c, x0, y0, k):
        for row in range(n_rad):
            pts = np.stack([(X[row] - x0) * k, (Y[row] - y0) * k], 1)
            cv2.polylines(c, [np.round(np.r_[pts, pts[:1]]).astype(np.int32)], False, YELLOW, 1, cv2.LINE_AA)
        for j in range(0, n_theta, 3):
            cv2.line(c, _pt((X[0, j] - x0) * k, (Y[0, j] - y0) * k), _pt((X[-1, j] - x0) * k, (Y[-1, j] - y0) * k), YELLOW, 1, cv2.LINE_AA, 4)
    return eye_canvas(p.enh, p, draw)


def strip(img, scale=2):
    return np.repeat(np.repeat(rgb(img), scale, 0), scale, 1)


def noise_view(noise, scale=2):
    """Noise mask: trắng = dùng được, đen = bị che (mí, phản xạ, ngoài iris)."""
    return strip((~noise).astype(np.uint8) * 255, scale)


def code_view(code, mask, scale=2):
    """IrisCode: 2 mặt phẳng bit (phần thực, phần ảo) xếp dọc; bit bị che xám."""
    planes = np.concatenate([code[..., 0], code[..., 1]], 0).astype(np.uint8) * 255
    m = np.concatenate([mask[..., 0], mask[..., 1]], 0)
    return strip(np.where(m, planes, 110).astype(np.uint8), scale)


def emb_view(emb, scale=14):
    """Vector embedding 512 chiều xếp 16 × 32, màu theo giá trị (đối xứng quanh 0)."""
    import matplotlib
    a = emb.reshape(16, -1)
    v = np.abs(a).max() + 1e-9
    img = (matplotlib.colormaps["coolwarm"]((a / v + 1) / 2)[..., :3] * 255).astype(np.uint8)
    return np.repeat(np.repeat(img, scale, 0), scale, 1)


def cells_view(img, noise, cell, scale=2):
    """Dải 64×512 chia thành các ô của feature map embedder (mỗi ô → 16 kênh bằng Conv 1×1)."""
    out = strip(img, scale).copy()
    h, w = img.shape
    for x in range(0, w, cell):
        cv2.line(out, (x * scale, 0), (x * scale, h * scale), YELLOW, 1)
    for y in range(0, h, cell):
        cv2.line(out, (0, y * scale), (w * scale, y * scale), YELLOW, 1)
    return out


def match_plot(details, threshold, name="fusion", size=(6.0, 3.2)):
    """Cột điểm fusion của các ứng viên + đường ngưỡng."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=size, dpi=100)
    canvas_ = FigureCanvasAgg(fig)
    ax = fig.subplots()
    names = [d["identity"] for d in details]
    vals = [d["fused"] for d in details]
    ax.bar(range(len(vals)), vals, color=["#1e8449" if v >= threshold else "#7f8c8d" for v in vals])
    ax.axhline(threshold, color="#c0392b", ls="--", lw=1.5, label=f"ngưỡng {threshold:.2f}")
    ax.set_xticks(range(len(vals)), names, rotation=20, fontsize=8)
    ax.set_ylabel(f"điểm {name}")
    ax.set_title("Top ứng viên so với ngưỡng")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    canvas_.draw()
    return np.asarray(canvas_.buffer_rgba())[..., :3].copy()
