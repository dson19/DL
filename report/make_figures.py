"""
Hình minh hoạ cho report: pipeline trên 1 ảnh thật và kiến trúc embedder → report/figures/*.pdf.

Chạy: python report/make_figures.py                 # ảnh mặc định (cần data/ và src/runs/ — kết quả train)
      python report/make_figures.py --stem S5253L03
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # DL/src

import argparse

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.patches import FancyArrowPatch, Rectangle

from iris.config import load_config, resolve
from iris.data.preprocess import clahe, read_gray
from iris.localize import fit_circles, iris_points, largest_component
from iris.normalize import normalize
from iris.embedder.evaluate import all_scores, load_set
from iris.embedder.model import load_model as load_embedder
from iris.eval.harness import choose_thresholds
from iris.segment.model import IRIS, PUPIL, load_model, predict

OUT = Path(__file__).resolve().parent / "figures"
FINAL = "models/arciris_ft"                                      # embedder của hệ thống cuối (ArcIris fine-tune)
MNV3 = "embed_fixed/mnv3_os32_grid_ch16_d512"                       # MobileNetV3 cấu hình chốt, seed 42 (trong runs/)
DISTILL = "embed/mnv3_distill_arciris_proj_head"                    # distill ArcIris ft → MobileNetV3 (lớp chiếu, head từ MNv3), seed 42
GREEN, RED, BLUE = (0.2, 0.8, 0.2), (0.9, 0.2, 0.2), (0.25, 0.45, 0.85)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("→", OUT / f"{name}.pdf")


def overlay(gray, cls, alpha=0.45):
    rgb = np.repeat(gray[..., None], 3, -1).astype(np.float32) / 255
    for c, col in ((IRIS, GREEN), (PUPIL, RED)):
        m = cls == c
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(col)
    return rgb


def draw_circle(ax, c, color, **kw):
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(c[0] + c[2] * np.cos(t), c[1] + c[2] * np.sin(t), color=color, lw=1.2, **kw)
    ax.plot(c[0], c[1], "+", color=color, ms=6, mew=1.2)


def pipeline_figure(cfg, stem, device):
    md = pd.read_csv(resolve(cfg["data"]["metadata"]))
    path = md[md.path.str.contains(f"/{stem}.")].path.iloc[0]
    raw = read_gray(path)
    x = clahe(raw, cfg)
    model = load_model(cfg["segmentation"], device)
    cls = predict(model, x, cfg["segmentation"]).argmax(0).astype(np.uint8)
    f = fit_circles(cls, cfg)
    n = normalize(raw, cls, cfg)
    assert n["ok"], n["fail"]

    fig = plt.figure(figsize=(7.2, 4.9))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 0.62, 0.55], hspace=0.3, wspace=0.06)
    panels = [("1. Ảnh gốc (NIR)", raw, None), ("2. CLAHE", x, None), ("3. Segmentation", overlay(x, cls), None),
              ("4. Fit 2 đường tròn", x, f)]
    for i, (title, img, fit) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img, cmap="gray", vmin=0, vmax=255) if img.ndim == 2 else ax.imshow(img)
        if fit is not None:
            draw_circle(ax, fit["pupil"], RED)
            draw_circle(ax, fit["iris"], GREEN)
        ax.set_title(title)
        ax.axis("off")
    ax = fig.add_subplot(gs[1, :])
    strip = np.repeat(n["img512"][..., None], 3, -1).astype(np.float32) / 255
    noise = n["noise512"]
    strip[noise] = 0.55 * strip[noise] + 0.45 * np.array(RED)
    ax.imshow(strip, aspect="auto")
    ax.set_title("5. Rubber sheet → dải 64×512 (đỏ = noise: mí, lông mi, phản xạ)")
    ax.set_xticks([0, 128, 256, 384, 511], ["0", "π/2", "π", "3π/2", "2π"])
    ax.set_yticks([0, 63], ["biên pupil", "biên iris"])
    ax.tick_params(length=2)

    ax = fig.add_subplot(gs[2, :])                                  # 6–7: trích đặc trưng → so khớp
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    box(ax, 0.1, 0.7, 7.0, 1.75, "6. Embedder (ArcIris fine-tune)\n→ embedding 512 chiều", fs=7.5)
    box(ax, 8.0, 0.7, 7.4, 1.75, "7. So khớp với gallery\ncosine, ngưỡng hiệu chỉnh\ntừ gallery", fs=7.5)
    box(ax, 16.2, 0.7, 3.7, 1.75, "danh tính\nhoặc từ chối", fc="#fff4dd", ec="darkorange", fs=7.5)
    arrow(ax, 7.15, 1.57, 7.95, 1.57)
    arrow(ax, 15.45, 1.57, 16.15, 1.57)
    save(fig, "pipeline")
    return n


def box(ax, x, y, w, h, text, fc="#eef2fb", ec=BLUE, fs=8):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1, color="0.3"))


def architecture_figure():
    """Sơ đồ khối embedder: tên lớp trong hộp, shape tensor ghi cạnh mũi tên."""
    steps = [  # (khối, shape SAU khối)
        ("Dải normalized", "1 × 64 × 512"),
        ("Circular pad 32 (chiều ngang)", "1 × 64 × 576"),
        ("MobileNetV3-Large (ImageNet), output stride 32", "960 × 2 × 18"),
        ("Cắt phần pad: bỏ 1 ô mỗi bên", "960 × 2 × 16"),
        ("Conv 1×1 trên từng ô: 960 → 16 kênh", "16 × 2 × 16"),
        ("Flatten (nối 32 ô)", "512"),
        ("Linear 512 → 512 + BatchNorm1d", "512"),
        ("Chuẩn hoá L2 → embedding (so khớp cosine)", "512"),
    ]
    h, gap = 0.62, 0.42
    H = len(steps) * (h + gap)
    fig, ax = plt.subplots(figsize=(6.0, (H + 0.5) * 0.62))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, H + 0.5)
    ax.axis("off")
    for i, (name, shape) in enumerate(steps):
        y = H - (i + 1) * (h + gap) + gap
        first, last = i == 0, i == len(steps) - 1
        fc, ec = ("#fff4dd", "darkorange") if first or last else ("#eef2fb", BLUE)
        box(ax, 0.2, y, 8.3, h, name, fc=fc, ec=ec, fs=8.5)
        ax.text(8.9, y + h / 2, shape, va="center", fontsize=8.5, family="monospace")
        if not last:
            arrow(ax, 4.35, y - 0.02, 4.35, y - gap + 0.02)
    ax.text(8.9, H + 0.35, "shape (C × H × W)", va="top", fontsize=7.5, color="0.4")
    save(fig, "architecture")


def labelled_test(cfg, model):
    """Thousand test có nhãn UFPR → DataFrame stem, IoU iris / pupil, cùng ảnh CLAHE và mask dự đoán."""
    md = pd.read_csv(resolve(cfg["data"]["metadata"]))
    md.index = md.path.map(lambda q: Path(q).stem)
    lab_dir = resolve(cfg["segment_labels"]["labels_dir"])
    stems = sorted(s for s in (q.stem for q in lab_dir.glob("*.png")) if md.loc[s].split == "test")
    rows, cache = [], {}
    for s in stems:
        x = clahe(read_gray(md.loc[s].path), cfg)
        pred = predict(model, x, cfg["segmentation"]).argmax(0).astype(np.uint8)
        gt = cv2.imread(str(lab_dir / f"{s}.png"), cv2.IMREAD_GRAYSCALE)
        iou = {c: ((pred == c) & (gt == c)).sum() / max(((pred == c) | (gt == c)).sum(), 1) for c in (IRIS, PUPIL)}
        rows.append({"stem": s, "iou_iris": iou[IRIS], "iou_pupil": iou[PUPIL]})
        cache[s] = (x, pred)
    return pd.DataFrame(rows).set_index("stem"), cache


def pairs_figure(groups, cache, draw, name):
    """groups: {nhóm: [(stem, chú thích)]} → mỗi nhóm 1 nửa hình (trái: ảnh dễ, phải: ảnh khó; không ghi tiêu đề), mỗi ca 1 cặp (trái: CLAHE, phải: kết quả)."""
    n = max(len(v) for v in groups.values())
    fig, axes = plt.subplots(n, 2 * len(groups), figsize=(7.2, 1.42 * n + 0.35))
    axes = np.atleast_2d(axes)
    for col, (title, items) in enumerate(groups.items()):
        for row in range(n):
            a, b = axes[row, 2 * col], axes[row, 2 * col + 1]
            a.axis("off"); b.axis("off")
            if row >= len(items):
                continue
            s, note = items[row]
            a.imshow(cache[s][0], cmap="gray", vmin=0, vmax=255)
            a.set_title(s, fontsize=7, pad=2)
            draw(b, s)
            b.set_title(note, fontsize=7, pad=2)
    plt.subplots_adjust(wspace=0.03, hspace=0.18, left=0.01, right=0.99, top=0.97, bottom=0.01)
    save(fig, name)


def pick(ranked, k):
    """k ảnh đầu của danh sách đã xếp hạng, mỗi người một ảnh."""
    seen, out = set(), []
    for s in ranked:
        if s[:5] not in seen:
            seen.add(s[:5]); out.append(s)
        if len(out) == k:
            break
    return out


def seg_demo(df, cache, k=3):
    note = lambda s: f"IoU iris {df.loc[s].iou_iris:.3f}, pupil {df.loc[s].iou_pupil:.3f}"
    order = df.sort_values("iou_iris", ascending=False).index.tolist()
    groups = {"Dễ": [(s, note(s)) for s in pick(order, k)], "Khó": [(s, note(s)) for s in pick(order[::-1], k)]}
    pairs_figure(groups, cache, lambda ax, s: ax.imshow(overlay(*cache[s])), "seg_demo")


def occluded(pred, circle):
    """Tỉ lệ vành iris (trong đường tròn iris, ngoài pupil) không phải iris trong mask — bị mí / lông mi che."""
    h, w = pred.shape
    yy, xx = np.mgrid[:h, :w]
    ring = (np.hypot(xx - circle[0], yy - circle[1]) <= circle[2]) & (pred != PUPIL)
    return 1 - (pred[ring] == IRIS).mean()


def fit_demo(cfg, df, cache, k=2):
    fits = {s: fit_circles(cache[s][1], cfg) for s in df.index}
    occl = {s: occluded(cache[s][1], f["iris"]) for s, f in fits.items() if f["fail"] is None}
    order = sorted(occl, key=occl.get)
    note = lambda s: f"iris bị che {occl[s] * 100:.0f}%"
    groups = {"Dễ": [(s, note(s)) for s in pick(order, k)], "Khó": [(s, note(s)) for s in pick(order[::-1], k)]}

    def draw(ax, s):
        x, pred = cache[s]
        f = fits[s]
        ax.imshow(x, cmap="gray", vmin=0, vmax=255)
        pts, _, _ = iris_points(largest_component(pred == IRIS), f["pupil"][:2], cfg["fit"])
        ax.plot(pts[:, 0], pts[:, 1], ".", color="yellow", ms=1.5)            # điểm biên iris trên 2 cung ±10°
        draw_circle(ax, f["pupil"], RED)
        draw_circle(ax, f["iris"], GREEN)
    pairs_figure(groups, cache, draw, "fit_demo")

def error_demo(cfg, device, extra=(), split="val", name="error_demo", n_rej=6):
    """Hệ thống cuối (ArcIris fine-tune) trên `split` (val / thousand_test), mọi người đều đăng ký, ngưỡng FPIR 1% chọn
    trên chính tập đó: 2 ca top-1 sai + `n_rej` ca bị từ chối điểm thấp nhất (mỗi người 1 ca) + `extra`.
    Cột: probe | kết quả hệ thống | ground truth (ảnh gallery đúng người giống nhất)."""
    run = resolve(FINAL)
    cfg = dict(cfg, embedder=load_config(run / "config.yaml")["embedder"])
    model = load_embedder(cfg["embedder"], device, run / "best.pth")
    v = load_set(cfg, split)
    S = all_scores(cfg, model, v, device, ("embedder",))[0]["embedder"]      # hệ thống cuối: ArcIris ft (không fusion)
    it, ok, stems = v["items"], v["ok"], np.array(v["stems"])
    role, cls = it.role.to_numpy(), it.cls.to_numpy()
    thr = choose_thresholds(S, it, ok, targets=(0.01,))[0.01]
    gal, pr = np.flatnonzero((role == "gallery") & ok), np.flatnonzero((role == "probe") & ok)
    X = S[np.ix_(pr, gal)]
    top, best = X.argmax(1), X.max(1)
    wrong = cls[gal[top]] != cls[pr]
    rejected = ~wrong & (best < thr)
    by_score = lambda m: [i for i in np.flatnonzero(m)[np.argsort(best[m])]]
    rows, seen = [], set()
    for idx, k in ((by_score(wrong), 2), (by_score(rejected), n_rej)):
        n = 0
        for i in idx:
            if stems[pr[i]][:5] in seen or n == k:
                continue
            seen.add(stems[pr[i]][:5]); rows.append(i); n += 1
    rows += [int(np.flatnonzero(stems[pr] == s)[0]) for s in extra if s[:5] not in seen]
    md = pd.read_csv(resolve(cfg["data"]["metadata"]))
    md.index = md.path.map(lambda q: Path(q).stem)
    img = lambda s: clahe(read_gray(md.loc[s].path), cfg)
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.2, 1.95 * len(rows)))
    for i, (a, b, c) in zip(rows, np.atleast_2d(axes)):
        s = stems[pr[i]]
        true_g = np.flatnonzero(cls[gal] == cls[pr[i]])
        jt = true_g[int(np.argmax(X[i, true_g]))]
        a.imshow(img(s), cmap="gray", vmin=0, vmax=255)
        a.set_title(f"probe {s}", fontsize=7.5, pad=2)
        if wrong[i]:
            b.imshow(img(stems[gal[top[i]]]), cmap="gray", vmin=0, vmax=255)
            verdict = "≥ ngưỡng → nhận nhầm" if best[i] >= thr else "< ngưỡng → từ chối"
            b.set_title(f"Top-1: {stems[gal[top[i]]]} (người khác)\n{best[i]:.2f} {verdict}", fontsize=7, color=RED, pad=2)
        else:
            b.set_facecolor("0.93")
            b.text(0.5, 0.5, f"TỪ CHỐI\nđiểm cao nhất {best[i]:.2f}\n< ngưỡng {thr:.2f}\n(điểm cao nhất vẫn là đúng người)",
                   ha="center", va="center", fontsize=8, color=RED, transform=b.transAxes)
            b.set_title("kết quả: từ chối", fontsize=7.5, color=RED, pad=2)
        c.imshow(img(stems[gal[jt]]), cmap="gray", vmin=0, vmax=255)
        c.set_title(f"ground truth: {stems[gal[jt]]} (điểm {X[i, jt]:.2f})", fontsize=7.5, color=(0.1, 0.55, 0.1), pad=2)
        for ax in (a, b, c):
            ax.set_xticks([]); ax.set_yticks([])
            if ax is not b or wrong[i]:
                ax.axis("off")
    plt.subplots_adjust(wspace=0.03, hspace=0.24 if wrong.any() else 0.15, left=0.01, right=0.99, top=0.97, bottom=0.01)
    save(fig, name)

def normalize_demo(cfg, device, stems=("S5048L00", "S5003L03")):
    """2 ảnh lấy từ hình fit_demo. Mỗi hàng: ảnh fit (CLAHE + 2 đường tròn + điểm biên iris) → dải rubber sheet 64×512
    (đỏ = noise). Dải đọc từ .npz mà embedder / IrisCode dùng; fit vẽ lại từ mask dự đoán như fit_demo."""
    md = pd.read_csv(resolve(cfg["data"]["metadata"]))
    md.index = md.path.map(lambda q: Path(q).stem)
    proc = resolve(cfg["data"]["processed_dir"])
    model = load_model(cfg["segmentation"], device)
    fig = plt.figure(figsize=(7.2, 1.6 * len(stems) + 0.1))
    gs = fig.add_gridspec(len(stems), 3, width_ratios=[1, 0.12, 2.75], wspace=0.02, hspace=0.42)
    for i, s in enumerate(stems):
        x = clahe(read_gray(md.loc[s].path), cfg)
        pred = predict(model, x, cfg["segmentation"]).argmax(0).astype(np.uint8)
        f = fit_circles(pred, cfg)
        a = fig.add_subplot(gs[i, 0])
        a.imshow(x, cmap="gray", vmin=0, vmax=255)
        pts, _, _ = iris_points(largest_component(pred == IRIS), f["pupil"][:2], cfg["fit"])
        a.plot(pts[:, 0], pts[:, 1], ".", color="yellow", ms=1.5)
        draw_circle(a, f["pupil"], RED)
        draw_circle(a, f["iris"], GREEN)
        a.set_title(f"fit: {s}", fontsize=7.5, pad=2)
        a.axis("off")
        m = fig.add_subplot(gs[i, 1])
        m.axis("off")
        m.annotate("", xy=(1, 0.5), xytext=(0, 0.5), xycoords="axes fraction",
                   arrowprops=dict(arrowstyle="-|>", color="0.3", lw=1.2))
        z = np.load(proc / f"{s}.npz")
        b = fig.add_subplot(gs[i, 2])
        strip = np.repeat(z["img512"][..., None], 3, -1).astype(np.float32) / 255
        noise = z["noise512"]
        strip[noise] = 0.55 * strip[noise] + 0.45 * np.array(RED)
        b.imshow(strip, aspect="auto")
        b.set_title(f"normalize: dải 64×512, vùng dùng được {float(z['valid']) * 100:.0f}%", fontsize=7.5, pad=2)
        b.set_xticks([0, 128, 256, 384, 511], ["0", "π/2", "π", "3π/2", "2π"], fontsize=7)
        b.yaxis.tick_right()
        b.set_yticks([0, 63], ["biên pupil", "biên iris"], fontsize=7)
        b.tick_params(length=2)
    save(fig, "normalize_demo")

QC_NOTE = {"spill": "spill: mask iris lòi ra ngoài vòng iris", "iris_arc": "thiếu điểm biên iris ở 2 cung ngang",
           "valid": "vùng iris dùng được < 40%", "offset": "tâm pupil lệch xa tâm iris",
           "pupil_points": "thiếu điểm biên pupil", "residual": "fit pupil sai số lớn"}


def qc_demo(cfg, device, reasons=("spill", "iris_arc", "valid", "offset")):
    """Mỗi lý do trượt QC 1 ảnh Thousand (ưu tiên test). Cặp: trái = CLAHE, phải = mask dự đoán + đường tròn (nếu fit được)."""
    md = pd.read_csv(resolve(cfg["data"]["metadata"]))
    md.index = md.path.map(lambda q: Path(q).stem)
    rep = pd.read_csv(resolve(cfg["data"]["processed_dir"]) / "report.csv")
    rep = rep[(~rep.ok) & (rep.dataset == "thousand")].assign(o=lambda d: d.split.map({"test": 0, "val": 1, "train": 2}))
    model = load_model(cfg["segmentation"], device)
    proc = resolve(cfg["data"]["processed_dir"])
    stems = [rep[rep.fail == k].sort_values(["o", "stem"]).stem.iloc[0] for k in reasons]
    n = (len(stems) + 1) // 2
    fig, axes = plt.subplots(n, 4, figsize=(7.2, 1.42 * n + 0.2))
    for i, (s, k) in enumerate(zip(stems, reasons)):
        a, b = axes[i // 2, 2 * (i % 2)], axes[i // 2, 2 * (i % 2) + 1]
        x = clahe(read_gray(md.loc[s].path), cfg)
        pred = predict(model, x, cfg["segmentation"]).argmax(0).astype(np.uint8)
        a.imshow(x, cmap="gray", vmin=0, vmax=255)
        a.set_title(s, fontsize=7, pad=2)
        b.imshow(overlay(x, pred))
        z = np.load(proc / f"{s}.npz")
        for key, col in (("pupil", RED), ("iris", GREEN)):
            if key in z.files:
                draw_circle(b, z[key], "yellow" if key == "iris" else "white")
        b.set_title(QC_NOTE[k], fontsize=7, color=RED, pad=2)
        a.axis("off"); b.axis("off")
    plt.subplots_adjust(wspace=0.03, hspace=0.18, left=0.01, right=0.99, top=0.95, bottom=0.01)
    save(fig, "qc_demo")


SERIES = ("#257de0", "#f47230", "#00b894")                    # xanh / cam / ngọc — thứ tự cố định
SEG_RUNS = (("UNet++ MobileNetV2", "UnetPlusPlus_mobilenet_v2_e30"), ("UNet++ ResNet34", "UnetPlusPlus_resnet34_e30"),
            ("U-Net MobileNetV2", "Unet_mobilenet_v2_e30"))
EMB_RUNS = (("MobileNetV3", MNV3), ("ResNet34", "embed_fixed/r34_os32_grid_ch16_d512"))   # đường dẫn trong runs/
DISTILL_RUNS = (("seed 42", DISTILL), ("seed 43", DISTILL + "_s43"), ("seed 44", DISTILL + "_s44"))


def _curves(axes, runs, root, cols, best_col, best_fn):
    """Mỗi run 1 màu, mỗi cột log.csv 1 ô; chấm tròn = epoch được giữ (best)."""
    for (name, run), col in zip(runs, SERIES):
        if not (resolve(root) / run / "log.csv").exists():
            continue
        log = pd.read_csv(resolve(root) / run / "log.csv")
        if "kd" in log:                                              # distill: loss = ArcFace + w·(1 − cos) → chỉ vẽ phần ArcFace
            w = yaml.safe_load(open(resolve(root) / run / "config.yaml"))["embedder"]["train"]["distill"]["weight"]
            log["loss"] = log["loss"] - w * log["kd"]
        for ax, (c, scale, style) in zip(axes, cols):
            d = log[["epoch", c]].dropna()
            ax.plot(d["epoch"], d[c] * scale, color=col, lw=1.4, ls=style, label=name if style == "-" else None)
        e = best_fn(log)
        b = log.set_index("epoch").loc[e]
        for ax, (c, scale, style) in zip(axes, cols):
            if c in best_col and not pd.isna(b[c]):
                ax.plot(e, b[c] * scale, "o", color=col, ms=5, mec="white", mew=1)
    for ax in axes:
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xlabel("epoch")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)


def training_curves():
    """Đường cong train: segmentation (3 model) và embedder (3 backbone, cấu hình chốt OS32 512-d, seed 42)."""
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.6))
    _curves(axes, SEG_RUNS, "runs/seg", [("train_loss", 1, "--"), ("val_loss", 1, "-"), ("iou_iris", 1, "-"), ("iou_pupil", 1, "-")][1:],
            {"iou_iris", "iou_pupil", "val_loss"}, lambda log: int(log.loc[log["score"].idxmax(), "epoch"]))
    for (name, run), col in zip(SEG_RUNS, SERIES):                   # train loss nét đứt trên ô loss
        log = pd.read_csv(resolve("runs/seg") / run / "log.csv")
        axes[0].plot(log["epoch"], log["train_loss"], color=col, lw=1, ls="--", alpha=0.7)
    axes[0].set(title="Loss (solid: val, dashed: train)", yscale="log")
    axes[1].set(title="Val IoU iris", ylim=(0.85, 0.93))
    axes[2].set(title="Val IoU pupil", ylim=(0.90, 0.975))
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "train_seg")

    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.6))
    _curves(axes, EMB_RUNS, "runs", [("loss", 1, "-"), ("eer", 100, "-"), ("rank1", 100, "-")],
            {"eer", "rank1"}, lambda log: int(log.loc[log["eer"].idxmin(), "epoch"]))
    axes[0].set(title="ArcFace loss (train)")
    axes[1].set(title="Val EER (%)", yscale="log")
    axes[2].set(title="Val Rank-1 (%)", ylim=(80, 100))
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "train_embed")


ARC_RUNS = (("ArcIris fine-tune, lr 5e-5", "arciris_ft_lr5e5_e30"),)
ARC_REF = {"zs": (0.78, 2.51)}                                      # ArcIris chưa fine-tune trên val: EER, FNIR (%)


def arciris_curves():
    """Fine-tune ArcIris trên Thousand train (runs/embed_ext): loss, EER và FNIR @ FPIR 1% trên val mỗi epoch.
    Nét chấm: ArcIris chưa fine-tune (zero-shot) và MobileNetV3 (cấu hình chốt) trên val."""
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.6))
    _curves(axes, ARC_RUNS, "runs/embed_ext", [("loss", 1, "-"), ("eer", 100, "-"), ("fnir", 100, "-")],
            {"eer", "fnir"}, lambda log: int(log.loc[log["eer"].idxmin(), "epoch"]))
    mlog = pd.read_csv(resolve("runs") / MNV3 / "log.csv").dropna(subset=["eer"])
    mb = mlog.loc[mlog["eer"].idxmin()]                              # MobileNetV3 (cấu hình chốt) tại checkpoint được giữ
    for ax, zs, mn in ((axes[1], ARC_REF["zs"][0], 100 * mb["eer"]), (axes[2], ARC_REF["zs"][1], 100 * mb["fnir"])):
        ax.axhline(zs, color="0.35", lw=1, ls=":")
        ax.text(ax.get_xlim()[1], zs, " chưa ft", va="center", ha="left", fontsize=7, color="0.35")
        ax.axhline(mn, color="0.6", lw=1, ls="--")
        ax.text(ax.get_xlim()[1], mn, " MobileNetV3", va="center", ha="left", fontsize=7, color="0.45")
    for ax in axes:                                                  # chấm từng epoch
        for line in ax.get_lines():
            if line.get_linestyle() == "-" and len(line.get_xdata()) > 1:
                line.set(marker="o", ms=2.2)
        ax.set_xticks(range(0, 31, 5))
    axes[0].set(title="ArcFace loss (train)", yscale="log")
    axes[1].set(title="Val EER (%)", yscale="log")
    axes[2].set(title="Val FNIR @ FPIR 1% (%)", yscale="log")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    for ax in axes:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    axes[1].set_yticks([0.3, 0.5, 0.7, 1.0])
    axes[2].set_yticks([1, 1.5, 2, 3, 5])
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "train_arciris")


def distill_curves():
    """Distill ArcIris ft → MobileNetV3 (3 seed, mỗi seed khởi tạo từ MobileNetV3 cùng seed): phần ArcFace của loss,
    EER và FNIR @ FPIR 1% trên val. Nét đứt: MobileNetV3 seed 42 (checkpoint được giữ); nét chấm: ArcIris fine-tune."""
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.6))
    _curves(axes, DISTILL_RUNS, "runs", [("loss", 1, "-"), ("eer", 100, "-"), ("fnir", 100, "-")],
            {"eer", "fnir"}, lambda log: int(log.loc[log["eer"].idxmin(), "epoch"]))
    mlog = pd.read_csv(resolve("runs") / MNV3 / "log.csv").dropna(subset=["eer"])
    mb = mlog.loc[mlog["eer"].idxmin()]
    alog = pd.read_csv(resolve("runs/embed_ext") / ARC_RUNS[0][1] / "log.csv").dropna(subset=["eer"])
    ab = alog.loc[alog["eer"].idxmin()]
    for ax, c in ((axes[1], "eer"), (axes[2], "fnir")):
        for v, ls, col, name in ((100 * mb[c], "--", "0.6", " MobileNetV3"), (100 * ab[c], ":", "0.35", " ArcIris ft")):
            ax.axhline(v, color=col, lw=1, ls=ls)
            ax.text(20.4, v, name, va="center", ha="left", fontsize=7, color=col)
    for ax in axes:
        ax.set_xticks(range(0, 21, 5))
        ax.set_xlim(0, 20.3)
    axes[0].set(title="ArcFace loss (train)")
    axes[1].set(title="Val EER (%)", yscale="log")
    axes[2].set(title="Val FNIR @ FPIR 1% (%)", yscale="log")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    for ax in axes[1:]:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    axes[1].set_yticks([0.3, 0.5, 0.7, 1.0])
    axes[2].set_yticks([1, 2, 3, 5, 8])
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "train_distill")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="S5253L03", help="ảnh Thousand val dùng minh hoạ")
    ap.add_argument("--only", choices=["error", "error_test", "normalize", "qc", "curves", "arciris", "distill"], help="chỉ vẽ lại 1 hình")
    args = ap.parse_args()
    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.only == "curves":
        training_curves()
        sys.exit()
    if args.only == "arciris":
        arciris_curves()
        sys.exit()
    if args.only == "distill":
        distill_curves()
        sys.exit()
    if args.only:
        {"error": error_demo, "normalize": normalize_demo, "qc": qc_demo,
         "error_test": lambda c, d: error_demo(c, d, split="thousand_test", name="error_demo_test", n_rej=4)}[args.only](cfg, device)
        sys.exit()
    pipeline_figure(cfg, args.stem, device)
    architecture_figure()
    df, cache = labelled_test(cfg, load_model(cfg["segmentation"], device))
    seg_demo(df, cache)
    fit_demo(cfg, df, cache)
    error_demo(cfg, device)
    error_demo(cfg, device, split="thousand_test", name="error_demo_test", n_rej=4)
    normalize_demo(cfg, device)
    qc_demo(cfg, device)
    training_curves()
    arciris_curves()
    distill_curves()
