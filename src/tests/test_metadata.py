"""
Kiểm tra split của metadata — chạy: python -m pytest v2/tests -v

Sai ở đây (vd 1 người lọt vào cả train lẫn test) làm MỌI kết quả sau đó sai mà không báo lỗi.
"""

import pandas as pd
import pytest

from iris.config import load_config, resolve
from iris.data.metadata import scan, build_metadata


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def df(cfg):
    return build_metadata(cfg, scan(cfg))


def test_so_anh_moi_dataset(df):
    assert df.groupby("dataset").size().to_dict() == {"interval": 2639, "thousand": 20000}


def test_moi_nguoi_chi_o_1_split(df):
    assert (df.groupby("subject").split.nunique() == 1).all()


def test_so_nguoi_thousand(df, cfg):
    sc = cfg["split"]["thousand"]
    th = df[df.dataset == "thousand"]
    assert th.groupby("split").subject.nunique().to_dict() == {
        "train": sc["train"], "val": sc["val"], "test": sc["test"]}


def test_interval_chi_de_test(df):
    assert (df[df.dataset == "interval"].split == "test").all()


def test_v1_test_khop_v1(df):
    """49 người test của v1: đúng người, đúng số ảnh (141 gallery + 337 probe của v1)."""
    v1 = df[df.v1_test]
    assert set(v1.dataset) == {"interval"}
    assert v1.subject.nunique() == 49
    assert len(v1) == 141 + 337


def test_split_on_dinh(cfg):
    """Cùng seed → cùng kết quả (không phụ thuộc thứ tự quét file)."""
    a = build_metadata(cfg, scan(cfg))
    b = build_metadata(cfg, scan(cfg).sample(frac=1, random_state=0))   # xáo thứ tự dòng đầu vào
    key = ["path", "split", "v1_test"]
    assert a[key].sort_values("path").reset_index(drop=True).equals(b[key].sort_values("path").reset_index(drop=True))


def test_khop_metadata_da_luu(df, cfg):
    """Code mới (bỏ role) phải ra ĐÚNG split của file metadata đang dùng — nếu lệch, mọi số cũ không còn so được."""
    p = resolve(cfg["data"]["metadata"])
    if not p.exists():
        pytest.skip("chưa có metadata.csv")
    key = ["path", "split", "v1_test"]
    saved = pd.read_csv(p)[key].sort_values("path").reset_index(drop=True)
    assert df[key].sort_values("path").reset_index(drop=True).equals(saved)


def test_gallery_v1_khop_tung_anh(df):
    """Gallery do harness gán (2 ảnh đầu mỗi mắt) trên 49 người test v1 phải trùng TỪNG ảnh gallery của v1."""
    from iris.eval.protocol import eval_items
    v1_dir = resolve("../data/v1/normalized_gallery")      # <subject>_<eye>/<stem>.png, vd 201_L
    if not v1_dir.exists():
        pytest.skip("không có dữ liệu split của v1 để đối chiếu")
    items = eval_items(df, "interval", "test", v1_only=True, gallery_per_eye=2)
    assert ((items.role == "gallery").sum(), (items.role == "probe").sum()) == (141, 337)
    v1_gallery = {f"S1{p.parent.name}/{p.stem}" for p in v1_dir.rglob("*.png")}
    v2_gallery = {f"{r.class_id}/{r.path.rsplit('/', 1)[-1][:-4]}" for r in items[items.role == "gallery"].itertuples()}
    assert v1_gallery == v2_gallery
