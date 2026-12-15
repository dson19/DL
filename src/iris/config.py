"""
Load config YAML: base.yaml + (tuỳ chọn) file thí nghiệm ghi đè.

Usage:
  cfg = load_config()                              # configs/base.yaml
  cfg = load_config("configs/xxx.yaml")            # base + ghi đè (khi cần)
  cfg["model"]["dilation"]
  resolve(cfg["data"]["raw_root"])                 # đường dẫn trong yaml → tuyệt đối
"""

from pathlib import Path
import os
import copy

import yaml

# Thư mục v2/ — mốc cho base.yaml và mọi đường dẫn trong yaml, chạy từ cwd nào cũng được
ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs/base.yaml"


def resolve(p) -> Path:
    """Đường dẫn trong yaml (tương đối) → tuyệt đối, tính từ v2/.
    Chỉ gộp '..' theo chuỗi (normpath), KHÔNG đi theo symlink: data/ → /mnt/d/... vẫn giữ là <repo>/data/...
    (Path.resolve() đi theo symlink → relpath lưu vào metadata/nhãn thành ../../../mnt/d/..., hỏng khi đổi máy)."""
    return Path(os.path.normpath(ROOT / p))


def deep_merge(base: dict, override: dict, prefix: str = "") -> dict:
    """Gộp đệ quy: key trong override thay giá trị trong base, dict con thì gộp tiếp.
    Key không có trong base → báo lỗi (tránh gõ sai tên mà không biết)."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        key = f"{prefix}.{k}" if prefix else k
        if k not in out:
            raise KeyError(f"'{key}' không có trong base.yaml — gõ sai tên?")
        if isinstance(v, dict) and isinstance(out[k], dict):
            out[k] = deep_merge(out[k], v, key)
        else:
            out[k] = v
    return out


def load_config(exp_path=None, base_path=BASE_CONFIG) -> dict:
    with open(base_path) as f:
        cfg = yaml.safe_load(f)
    if exp_path is not None:
        with open(exp_path) as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    return cfg


def save_config(cfg: dict, run_dir: Path):
    """Lưu bản sao config đã gộp vào thư mục run — để biết model được train thế nào."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
