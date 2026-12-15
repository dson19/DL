"""Dataset segment: ảnh gốc + nhãn 3 lớp → augment (chỉ train, trên ảnh gốc) → CLAHE → chuẩn hoá (x/255 − 0.5)/0.5."""

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch

from iris.config import resolve
from iris.data.preprocess import clahe, read_gray
from iris.segment.model import NORM_MEAN, NORM_STD


def build_augment(aug_cfg):
    """Khoá = tên class albumentations, giá trị = tham số của class đó; thứ tự trong yaml = thứ tự áp dụng."""
    return A.Compose([getattr(A, name)(**params) for name, params in aug_cfg.items()])


class SegDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, split, train=False):
        super().__init__()
        self.cfg = cfg
        self.labels_dir = resolve(cfg["segment_labels"]["labels_dir"])

        md = pd.read_csv(resolve(cfg["data"]["metadata"]))
        stems = md.path.map(lambda p: Path(p).stem)
        split_of = dict(zip(stems, md.split))
        path_of = dict(zip(stems, md.path))

        self.stems = sorted(p.stem for p in self.labels_dir.glob("*.png") if split_of[p.stem] == split)

        self.paths = [path_of[s] for s in self.stems]

        self.aug = build_augment(cfg["segmentation"]["augment"]) if train else None

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        img = read_gray(self.paths[i])
        mask = cv2.imread(str(self.labels_dir / f"{self.stems[i]}.png"), cv2.IMREAD_GRAYSCALE)

        if self.aug is not None:
            out = self.aug(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        img = clahe(img, self.cfg)

        x = (img.astype(np.float32) / 255 - NORM_MEAN) / NORM_STD

        return torch.from_numpy(x)[None], torch.from_numpy(mask).long()
