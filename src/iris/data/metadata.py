"""
Metadata = 1 dòng / ảnh: path, dataset, subject, eye, class_id, split, v1_test

  split ∈ train | val | test
  Thousand: chia theo người 700/100/200
  Interval: toàn bộ → test (camera lạ); v1_test đánh dấu 49 người test của v1
  Vai gallery/probe/người lạ KHÔNG nằm ở đây: harness gán lúc đánh giá (cỡ gallery theo từng tập, người lạ chia ngẫu nhiên)
"""

import os
import random

import pandas as pd

from iris.config import ROOT, resolve


def scan(cfg) -> pd.DataFrame:
    """Quét ảnh gốc của mọi dataset → DataFrame (chưa có split)."""
    rows = []
    ext = cfg["data"]["image_ext"]
    for name, d in cfg["data"]["datasets"].items():
        root = resolve(d["root"])
        for p in sorted(root.glob(f"*/*/*{ext}")):             # <subject>/<eye>/<ảnh>
            subject = p.stem[:5]                                # S1001 / S5001 — mã CASIA
            eye = p.parent.name
            rows.append({
                "path": os.path.relpath(p, ROOT),            # tương đối từ v2/ → copy sang máy khác vẫn dùng được
                "dataset": name,
                "subject": subject,
                "eye": eye,
                "class_id": f"{subject}_{eye}",
            })
    return pd.DataFrame(rows)


def v1_test_subjects(interval_subjects: list[str], seed: int, n_train: int) -> set[str]:
    """Tái tạo đúng split v1 (split_dataset.py): shuffle danh sách subject đã sort, lấy từ index n_train."""
    ids = sorted(interval_subjects)
    random.Random(seed).shuffle(ids)            # = random.seed(seed); random.shuffle(ids) của v1
    return set(ids[n_train:])


def split_thousand(subjects: list[str], seed: int, sc: dict) -> dict:
    """Chia người Thousand → {subject: split}."""
    ids = sorted(subjects)
    random.Random(seed).shuffle(ids)
    n_tr, n_val = sc["train"], sc["val"]
    train, val, test = ids[:n_tr], ids[n_tr:n_tr + n_val], ids[n_tr + n_val:]
    assert len(test) == sc["test"], f"Thousand có {len(ids)} người, không khớp {sc}"
    return {s: "train" for s in train} | {s: "val" for s in val} | {s: "test" for s in test}


def build_metadata(cfg, df) -> pd.DataFrame:
    df = df.copy()
    sp = cfg["split"]

    # --- Thousand: train / val / test ---
    th = df.dataset == "thousand"
    split_map = split_thousand(df[th].subject.unique().tolist(), cfg["seed"], sp["thousand"])

    # --- Interval: toàn bộ → test (camera lạ, không train) ---
    df["split"] = df.subject.map(split_map).fillna("test")

    # --- Đánh dấu 49 người test của v1 ---
    it = df.dataset == "interval"
    v1 = v1_test_subjects(df[it].subject.unique().tolist(), sp["interval"]["v1_seed"], sp["interval"]["v1_train_subjects"])
    df["v1_test"] = df.subject.isin(v1)
    return df
