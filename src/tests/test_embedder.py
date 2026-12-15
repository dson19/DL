"""
Kiểm tra embedder trên dữ liệu giả — chạy: python -m pytest v2/tests -v
"""

import numpy as np
import pytest
import torch

from iris.config import load_config
from iris.embedder.dataset import augment, to_input
from iris.embedder.evaluate import fuse, impostor_stats
from iris.embedder.model import Arcface, Embedder, adapt_first_conv


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.mark.parametrize("backbone, os_, hw", [("resnet34", 16, (4, 36)), ("resnet34", 32, (2, 18)), ("efficientnet_b0", 16, (4, 36)),
                                                ("efficientnet_b0", 32, (2, 18)), ("mobilenetv3_large_100", 16, (4, 36)),
                                                ("mobilenetv3_large_100", 32, (2, 18))])
@pytest.mark.parametrize("ch", [1, 2])
def test_embedder_dung_kich_thuoc(cfg, backbone, os_, hw, ch):
    ec = {**cfg["embedder"], "backbone": backbone, "output_stride": os_, "in_channels": ch}
    m = Embedder(ec).eval()
    x = torch.rand(2, ch, 64, 512)
    assert tuple(m.backbone(torch.rand(2, ch, 64, 576))[-1].shape[2:]) == hw
    out = m(x)
    assert out.shape == (2, ec["embed_dim"])
    np.testing.assert_allclose(out.norm(dim=1).detach(), 1, atol=1e-5)


def test_grid_giu_vi_tri_nhay_voi_vi_tri_goc(cfg):
    torch.manual_seed(0)                                              # khởi tạo ngẫu nhiên → cố định để test không chập chờn
    ec = {**cfg["embedder"], "backbone": "mobilenetv3_large_100", "pool": "grid", "output_stride": 16}
    m = Embedder(ec).eval()
    assert m.head[0].in_features == ec["cell_channels"] * (64 // 16) * ec["width"] // ec["output_stride"]
    del m.backbone
    m.backbone = lambda x: [torch.nn.functional.avg_pool2d(x.repeat(1, 960, 1, 1), 16)]   # lưới chưa train cho ra gần như hằng số
    x = torch.randn(2, 1, cfg["normalize"]["height"], ec["width"])
    with torch.inference_mode():
        a, b = m(x), m(torch.roll(x, 128, dims=3))
    assert a.shape == (2, ec["embed_dim"]) and (a * b).sum(1).max() < 0.99


def test_conv_dau_gray_la_trung_binh_rgb_mask_bang_0():
    conv = torch.nn.Conv2d(3, 8, 3)
    net = torch.nn.Sequential(conv)
    rgb = conv.weight.data.clone()
    adapt_first_conv(net, 2, "zero")
    np.testing.assert_allclose(conv.weight.data[:, 0], rgb.mean(1), atol=1e-6)
    assert conv.weight.data[:, 1].abs().sum() == 0 and conv.in_channels == 2
    assert net(torch.rand(1, 2, 8, 8)).shape[1] == 8


def test_arcface_hoc_duoc():
    head = Arcface(10, 256)
    emb = torch.nn.functional.normalize(torch.rand(4, 256), dim=1)
    loss = head(emb, torch.tensor([0, 1, 2, 3]))
    loss.backward()
    assert torch.isfinite(loss) and head.W.grad is not None


def test_to_input_chuan_hoa_tren_vung_valid():
    img, noise = np.full((64, 512), 100, np.uint8), np.zeros((64, 512), bool)
    img[:, 256:] = 200
    noise[:32] = True
    x = to_input(img, noise, 2, "zscore", True)
    assert x.shape == (2, 64, 512) and x[0, ~torch.from_numpy(noise)].mean().abs() < 1e-3
    assert (x[0, :32] == 0).all() and (x[1, :32] == 0).all() and (x[1, 32:] == 1).all()
    assert to_input(img, noise, 1).shape == (1, 64, 512)


def test_to_input_co_dinh_khong_che_noise():
    """Mặc định (fixed, không che): (x/255 − 0.5)/0.5 cho mọi pixel, kể cả vùng noise."""
    img, noise = np.full((64, 512), 255, np.uint8), np.zeros((64, 512), bool)
    img[:, :256] = 0
    noise[:32] = True
    x = to_input(img, noise)
    assert x.shape == (1, 64, 512) and (x[0, :, :256] == -1).all() and (x[0, :, 256:] == 1).all()


def test_dich_vong_giu_lech_anh_va_noise(cfg):
    ac = {**cfg["embedder"]["augment"], "vertical_shift": 0, "vertical_scale": 0, "eyelid_occlusion_p": 0, "blur_p": 0, "brightness_contrast": 0}
    img = np.arange(512, dtype=np.uint8)[None].repeat(64, 0)
    noise = img > 200
    a, n = augment(img, noise, ac, np.random.default_rng(0))
    assert (n == (a > 200)).all()


def test_fusion_chuan_hoa_z_theo_impostor():
    import pandas as pd
    items = pd.DataFrame({"subject": ["a", "a", "b", "b"], "role": ["gallery", "probe", "gallery", "probe"]})
    s = {"items": items, "ok": np.ones(4, bool)}
    S1 = np.full((4, 4), np.nan); S1[:, [0, 2]] = [[1, .1], [.9, .2], [.1, 1], [.3, .8]]
    S2 = S1 * 10 + 5                                                  # cùng thứ tự, khác thang đo
    st = {"embedder": impostor_stats(S1, s), "iriscode": impostor_stats(S2, s)}
    F = fuse(S1, S2, st, 0.5)
    z1 = (S1 - st["embedder"][0]) / st["embedder"][1]
    np.testing.assert_allclose(F[:, [0, 2]], z1[:, [0, 2]])           # sau chuẩn hoá z, hai thang đo trùng nhau
    assert np.isnan(F[:, 1]).all()


def test_gallery_impostor_chi_dung_cap_gallery_khac_nguoi():
    import pandas as pd
    items = pd.DataFrame({"subject": ["a", "a", "b", "b"], "role": ["gallery", "probe", "gallery", "probe"]})
    S = np.full((4, 4), np.nan); S[:, [0, 2]] = [[1, .2], [99, 99], [.4, 1], [99, 99]]   # hàng probe không được dùng
    from iris.eval.harness import gallery_impostor_stats
    assert gallery_impostor_stats(S, items) == pytest.approx((0.3, 0.1))
