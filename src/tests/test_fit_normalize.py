"""
Kiểm tra fit đường tròn + rubber sheet trên mask tổng hợp (biết trước đáp án) — chạy: python -m pytest v2/tests -v
"""

import numpy as np
import pytest

from iris.config import load_config
from iris.localize import fit_circles, kasa, spill_ratio
from iris.normalize import normalize
from iris.segment.model import IRIS, PUPIL, build_model, predict

PUPIL_C, IRIS_C = (318.6, 244.2, 45.2), (322.3, 241.7, 118.4)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def synthetic(eyelid_rows=150):
    yy, xx = np.mgrid[:480, :640]
    m = np.zeros((480, 640), np.uint8)
    m[np.hypot(xx - IRIS_C[0], yy - IRIS_C[1]) <= IRIS_C[2]] = IRIS
    m[np.hypot(xx - PUPIL_C[0], yy - PUPIL_C[1]) <= PUPIL_C[2]] = PUPIL
    m[:eyelid_rows] = 0                                               # mí trên che phần trên iris
    return m


def test_kasa_chinh_xac_tren_diem_tren_duong_tron():
    t = np.linspace(0, 2 * np.pi, 50)
    pts = np.c_[100 + 30 * np.cos(t), 80 + 30 * np.sin(t)]
    np.testing.assert_allclose(kasa(pts), [100, 80, 30], atol=1e-6)


def test_fit_tim_dung_2_duong_tron_khi_mi_che(cfg):
    f = fit_circles(synthetic(), cfg)
    assert f["fail"] is None
    np.testing.assert_allclose(f["pupil"], PUPIL_C, atol=0.5)
    assert f["iris"][0] == pytest.approx(IRIS_C[0], abs=0.5)
    assert f["iris"][2] == pytest.approx(IRIS_C[2], abs=0.5)
    assert f["iris"][1] == pytest.approx(PUPIL_C[1], abs=0.5)        # tâm iris theo pupil dọc trung trực, bỏ lệch dọc thật −2.5 px


def test_fit_khong_loai_iris_vi_mi_cat_vao_trong(cfg):
    f = fit_circles(synthetic(eyelid_rows=190), cfg)                 # mí che sâu: biên ngang vẫn đúng, không có gì lòi ra ngoài vòng
    assert f["fail"] is None and f["spill"] < 0.01


def test_mask_lem_ra_ngoai_vong_thi_qc_truot(cfg):
    m = synthetic()
    m[350:470, 150:490] = IRIS                                       # lem xuống dưới iris (ví dụ lem sang lòng trắng / mí dưới)
    f = fit_circles(m, cfg)
    assert f["fail"] == "spill" and f["spill"] > cfg["qc"]["max_spill"]


def test_spill_ratio():
    yy, xx = np.mgrid[:100, :100]
    disc = np.hypot(xx - 50, yy - 50) <= 20
    assert spill_ratio(disc, (50, 50, 21)) == 0
    assert spill_ratio(disc, (50, 50, 10)) == pytest.approx(0.75, abs=0.02)


def test_khong_co_pupil_thi_qc_truot(cfg):
    m = synthetic()
    m[m == PUPIL] = 0
    assert fit_circles(m, cfg)["fail"] == "no_pupil"


def test_normalize_dung_khoa_va_kich_thuoc_nhu_v2(cfg):
    img = np.full((480, 640), 100, np.uint8)
    r = normalize(img, synthetic(), cfg)
    assert r["ok"]
    h = cfg["normalize"]["height"]
    for w in cfg["normalize"]["widths"]:
        assert r[f"img{w}"].shape == (h, w) and r[f"img{w}"].dtype == np.uint8
        assert r[f"noise{w}"].shape == (h, w) and r[f"noise{w}"].dtype == bool
    noise = r["noise512"]
    assert not noise[1:-3, :64].any()                                # cạnh phải (θ ≈ 0°): không bị mí che → không noise
                                                                     # (hàng 0 / cuối nằm ĐÚNG trên biên → có thể rơi vào pupil / nền;
                                                                     #  tâm iris bỏ lệch dọc −2.5 px → 2 hàng ngoài cùng góc dưới lọt ra ngoài iris)
    assert noise[-1, 384].all()                                      # phía trên (θ = 270°), sát biên iris: bị mí che → noise


def test_predict_anh_khong_chia_het_32(cfg):
    model = build_model(cfg["segmentation"]).eval()                  # trọng số ngẫu nhiên — chỉ kiểm tra kích thước
    out = predict(model, np.zeros((280, 320), np.uint8), cfg["segmentation"])
    assert out.shape == (cfg["segmentation"]["num_classes"], 280, 320)
