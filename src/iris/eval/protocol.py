"""Tập đánh giá cho harness, lấy từ metadata.

Harness tự chia người lạ ngẫu nhiên (3:1 × n_splits), nên ở đây MỌI người của tập đều có vai gallery/probe:
gallery = N ảnh đầu mỗi mắt (sort theo path), còn lại = probe.
"""
import numpy as np
import pandas as pd

from iris.config import resolve


def load_metadata(cfg):
    return pd.read_csv(resolve(cfg["data"]["metadata"]))


def eval_items(meta, dataset, split="test", v1_only=False, gallery_per_eye=2):
    d = meta[(meta.dataset == dataset) & (meta.split == split)]
    if v1_only:
        d = d[d.v1_test]
    d = d.sort_values("path").reset_index(drop=True).copy()
    d["cls"] = d.class_id
    d["role"] = np.where(d.groupby("cls").cumcount() < gallery_per_eye, "gallery", "probe")
    return d


def n_enrolled_ids(items, n_strangers):
    """Số danh tính (mắt) trong gallery mỗi lần chia — cỡ gallery lúc dùng, cho choose_thresholds."""
    return round(items.cls.nunique() * (1 - n_strangers / items.subject.nunique()))


def stem(path):
    return path.rsplit("/", 1)[-1][:-4]
