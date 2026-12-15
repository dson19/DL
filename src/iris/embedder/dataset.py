"""Dữ liệu cho embedder: đọc dải normalized + noise mask từ processed_dir (scripts/normalize_all.py)."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from iris.config import resolve


def to_input(img, noise, in_channels=1, input_norm="fixed", mask_noise=False):
    """img uint8 H×W, noise bool → tensor C×H×W [+ kênh mask].
    input_norm: fixed  = (x/255 − 0.5)/0.5, giống nhau cho mọi ảnh (như ArcIris) — mặc định, dùng cho mọi model;
                zscore = chuẩn hoá z theo vùng dùng được của từng ảnh (cách cũ của v2).
    mask_noise: vùng noise = 0. Chỉ nên đi với zscore: với fixed, 0 ≈ mức xám 128, sáng / tối hơn iris tuỳ camera."""
    valid = ~noise
    v = img.astype(np.float32)
    if input_norm == "zscore":
        ref = v[valid] if valid.any() else v
        x = (v - ref.mean()) / (ref.std() + 1e-6)
    else:
        x = (v / 255 - 0.5) / 0.5
    if mask_noise:
        x = np.where(valid, x, 0)
    ch = [x.astype(np.float32), valid.astype(np.float32)][:in_channels]
    return torch.from_numpy(np.stack(ch))


def glasses(img, rng):
    """Kính giả trên dải normalized (θ ngang, r dọc). KHÔNG đánh dấu noise — phản xạ mờ thật cũng lọt qua mask.
    Màng kính (giảm tương phản), vệt phản xạ mờ có sọc ở một cung góc, gọng kính mảnh cắt ngang dải."""
    h, w = img.shape
    v = img.astype(np.float32)
    cols, rows = np.arange(w), np.arange(h)[:, None]
    if rng.random() < 0.7:                                                        # màng kính: kéo về một mức sáng
        a = rng.uniform(0.05, 0.3)
        v = v * (1 - a) + a * rng.uniform(150, 220)
    if rng.random() < 0.6:                                                        # vệt phản xạ mờ
        c, half = rng.uniform(0, w), rng.uniform(0.03, 0.15) * w
        d = np.minimum(np.abs(cols - c), w - np.abs(cols - c)) / half
        stripes = 1 + 0.3 * np.sin(2 * np.pi * cols / rng.uniform(4, 12) + rng.uniform(0, 2 * np.pi))
        t = np.linspace(0, 1, h)[:, None]
        ramp = 1 - rng.uniform(0, 0.6) * (t if rng.random() < 0.5 else 1 - t)
        a = np.clip(rng.uniform(0.2, 0.6) * np.exp(-2 * d ** 2)[None] * stripes[None] * ramp, 0, 0.9)
        v = v * (1 - a) + a * rng.uniform(200, 255)
    if rng.random() < 0.3:                                                        # gọng kính
        y = rng.uniform(0, h) + rng.uniform(5, 25) * np.sin(2 * np.pi * cols / w + rng.uniform(0, 2 * np.pi))
        m = np.clip(1 - np.abs(rows - y[None]) / rng.uniform(1.5, 4), 0, 1) * rng.uniform(0.5, 0.9)
        v = v * (1 - m) + m * (rng.uniform(20, 60) if rng.random() < 0.5 else rng.uniform(200, 250))
    return np.clip(v, 0, 255).astype(np.uint8)


def augment(img, noise, ac, rng):
    """Augment dải normalized. Biến đổi hình học áp lên cả ảnh lẫn noise."""
    h, w = img.shape
    k = int(rng.integers(-ac["circular_shift"], ac["circular_shift"] + 1))        # dịch vòng theo θ: xoay đầu
    img, noise = np.roll(img, k, axis=1), np.roll(noise, k, axis=1)
    dv = int(round(rng.uniform(-ac["vertical_shift"], ac["vertical_shift"]) * h))
    img, noise = np.roll(img, dv, axis=0), np.roll(noise, dv, axis=0)
    if ac["vertical_scale"] > 0:
        nh = max(8, int(round(h * rng.uniform(1 - ac["vertical_scale"], 1 + ac["vertical_scale"]))))
        im2 = cv2.resize(img, (w, nh), interpolation=cv2.INTER_LINEAR)
        no2 = cv2.resize(noise.astype(np.uint8), (w, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
        if nh >= h:
            img, noise = im2[:h], no2[:h]
        else:
            img = np.vstack([im2, np.zeros((h - nh, w), img.dtype)])
            noise = np.vstack([no2, np.ones((h - nh, w), bool)])
    img, noise = img.copy(), noise.copy()
    if rng.random() < ac["eyelid_occlusion_p"]:                                   # mí giả: vòm parabol ở cung trên / dưới
        center = (0.75 if rng.random() < 0.6 else 0.25) * w + rng.normal(0, w / 32)
        half = rng.uniform(0.08, 0.2) * w
        top = rng.uniform(0.3, 0.8) * h
        cols = np.arange(w)
        dist = np.minimum(np.abs(cols - center), w - np.abs(cols - center)) / half
        start = np.where(dist < 1, top + (h - top) * dist ** 2, h)
        occ = np.arange(h)[:, None] >= start[None]
        img[occ] = np.clip(rng.uniform(140, 230) + rng.normal(0, 8, occ.sum()), 0, 255).astype(img.dtype)
        noise |= occ
    if ac["glasses_p"] > 0 and rng.random() < ac["glasses_p"]:                   # chỉ rút số ngẫu nhiên khi bật → run cũ tái lập y hệt
        img = glasses(img, rng)
    if rng.random() < ac["blur_p"]:
        img = cv2.GaussianBlur(img, (int(rng.choice([3, 5])),) * 2, 0)
    bc = ac["brightness_contrast"]
    if bc > 0:
        img = np.clip(img.astype(np.float32) * rng.uniform(1 - bc, 1 + bc) + rng.uniform(-bc, bc) * 100,
                      0, 255).astype(np.uint8)
    return img, noise


def load_report(cfg):
    rep = pd.read_csv(resolve(cfg["data"]["processed_dir"]) / "report.csv").fillna({"fail": ""})
    return rep.set_index("stem")


def train_items(cfg):
    """Ảnh train: đạt QC và valid ≥ min_valid → stems, nhãn 0…N−1, số lớp."""
    ec = cfg["embedder"]
    md = pd.read_csv(resolve(cfg["data"]["metadata"]))
    md["stem"] = md.path.map(lambda p: Path(p).stem)
    df = md[md.dataset.isin(ec["train"]["datasets"]) & (md.split == "train")].join(load_report(cfg)[["ok", "valid"]], on="stem")
    df = df[df.ok & (df.valid >= ec["min_valid"])].sort_values("path")
    classes = sorted(df.class_id.unique())
    label_of = {c: i for i, c in enumerate(classes)}
    return df.stem.tolist(), df.class_id.map(label_of).tolist(), len(classes)


class EmbedDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, stems, labels=None, train=False, shift=0):
        ec = cfg["embedder"]
        self.proc_dir = resolve(cfg["data"]["processed_dir"])
        self.stems, self.labels, self.shift = stems, labels, shift
        self.width, self.in_channels = ec["width"], ec["in_channels"]
        self.input_norm, self.mask_noise = ec["input_norm"], ec["mask_noise"]
        self.height = ec["height"]
        self.aug = ec["augment"] if train else None

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        z = np.load(self.proc_dir / f"{self.stems[i]}.npz")
        key = f"img{self.width}"
        if key in z.files:
            img, noise = z[key], z[f"noise{self.width}"]
        else:                                                                     # ảnh trượt fit: harness bỏ qua qua `ok`
            img, noise = np.zeros((self.height, self.width), np.uint8), np.ones((self.height, self.width), bool)
        if self.shift:
            img, noise = np.roll(img, self.shift, axis=1), np.roll(noise, self.shift, axis=1)
        if self.aug is not None:
            rng = np.random.default_rng(torch.randint(0, 2 ** 31, ()).item())     # theo seed torch của worker → tái lập được
            img, noise = augment(img, noise, self.aug, rng)
        x = to_input(img, noise, self.in_channels, self.input_norm, self.mask_noise)
        return (x, self.labels[i]) if self.labels is not None else x
