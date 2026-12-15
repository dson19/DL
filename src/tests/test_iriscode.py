"""Kiểm tra IrisCode trên dải ngẫu nhiên — chạy: python -m pytest v2/tests -v"""

import numpy as np

from iris.classic import iriscode as ic

H, W, WAVELENGTH, SIGMA_ON_F, SHIFTS = 64, 256, 24, 0.5, 10


def similarity(imgs):
    tpls = [ic.encode(x, np.zeros(x.shape, bool), WAVELENGTH, SIGMA_ON_F) for x in imgs]
    S, _, _ = ic.gallery_similarity(tpls, np.arange(len(imgs)), SHIFTS, n_ref=None)
    return S


def test_xoay_dau_van_khop():
    rng = np.random.default_rng(0)
    a = (rng.random((H, W)) * 255).astype(np.uint8)
    b = np.roll(a, 5, axis=1)                                  # xoay 5 cột < SHIFTS
    c = (rng.random((H, W)) * 255).astype(np.uint8)
    S = similarity([a, b, c])
    assert S[0, 1] > 0.99                                      # cùng mắt, chỉ xoay → HD ≈ 0
    assert S[0, 2] < 0.7                                       # khác mắt → HD ≈ 0.5


def test_bit_bi_che_khong_tinh():
    rng = np.random.default_rng(1)
    a = (rng.random((H, W)) * 255).astype(np.uint8)
    noise = np.zeros(a.shape, bool)
    noise[:, :100] = True
    _, m = ic.encode(a, noise, WAVELENGTH, SIGMA_ON_F)
    assert not m[:, :100].any() and m[:, 100:].mean() > 0.8
