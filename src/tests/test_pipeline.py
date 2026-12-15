"""
Kiểm tra pipeline 1 ảnh (iris/pipeline.py) — chạy: python -m pytest tests/test_pipeline.py -v
Phần dữ liệu thật (so với kết quả batch trong processed_dir) tự skip nếu thiếu checkpoint / dữ liệu.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from iris.classic import iriscode as ic
from iris.config import load_config, resolve
from iris.embedder.evaluate import embed as batch_embed
from iris.embedder.evaluate import fuse
from iris.eval.harness import _gallery_threshold
from iris.eval.protocol import eval_items, load_metadata, stem
from iris import viz
from iris.pipeline import (DEFAULT_RUN, IdentifyResult, IrisSystem, Processed, build_demo_gallery, far_star, ground_truth, judge, load_demo_samples,
                           person_of, qc_rows, random_probe, eval_pool, to_gray, top_k)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


# ---------------------------------------------------------------------------
# Thuần, dữ liệu giả — không cần checkpoint
# ---------------------------------------------------------------------------
def synth_system(cfg, n_ids=6, per=3, seed=0, full_mask=True):
    """IrisSystem không nạp model, gallery giả: mỗi danh tính có 1 embedding gốc + nhiễu nhỏ, IrisCode ngẫu nhiên + lật vài bit."""
    s = IrisSystem.__new__(IrisSystem)
    s.cfg, s.fpir, s.n_ref, s.run_name = cfg, 0.01, None, "synthetic"
    s.clear()
    rng = np.random.default_rng(seed)
    D = cfg["embedder"]["embed_dim"]
    ids, emb, code = [], [], []
    for i in range(n_ids):
        e0, c0 = rng.normal(size=D), rng.random((64, 256, 2)) > 0.5
        for _ in range(per):
            e = e0 + 0.3 * rng.normal(size=D)
            flip = rng.random(c0.shape) < 0.1
            ids.append(f"P{i:02d}_L")
            emb.append(e / np.linalg.norm(e))
            code.append(c0 ^ flip)
    s.ids, s.src = ids, [f"x{i}" for i in range(len(ids))]
    s.emb, s.code = np.array(emb, np.float32), np.array(code)
    s.mask = np.ones_like(s.code) if full_mask else rng.random(s.code.shape[:3]).__gt__(0.12)[..., None].repeat(2, -1)   # che ngẫu nhiên ~12% → số bit so được khác nhau
    return s


def test_far_star_cong_thuc():
    assert far_star(0.01, 1) == pytest.approx(0.01)
    k = 60
    assert 1 - (1 - far_star(0.01, k)) ** k == pytest.approx(0.01)       # K lần thử độc lập → đúng FPIR
    assert far_star(0.01, 100) < far_star(0.01, 10) < far_star(0.05, 10)  # gallery lớn → FAR* chặt hơn


def test_person_of():
    assert person_of("S5001_L") == person_of("S5001_R") == "S5001"
    assert person_of("alice") == "alice"


def test_top_k_sap_xep_va_max_theo_danh_tinh():
    out = top_k([0.1, 0.9, 0.5, 0.7, 0.3], ["a", "a", "b", "c", "b"], k=2)
    assert out == [("a", 0.9), ("c", 0.7)]
    assert [n for n, _ in top_k([0.1, 0.2, 0.3], ["a", "b", "c"], k=10)] == ["c", "b", "a"]
    assert top_k([], [], 5) == []


def test_fusion_z_score():
    st = {"embedder": (0.0, 0.1), "iriscode": (0.5, 0.02)}
    f = fuse(np.array([0.3]), np.array([0.54]), st, 0.5)
    assert f[0] == pytest.approx(0.5 * 3 + 0.5 * 2)
    f = fuse(np.array([0.3]), np.array([0.54]), st, 1.0)               # w = 1 → chỉ embedder
    assert f[0] == pytest.approx(3.0)


def test_nguong_gallery_dung_cong_thuc():
    """Ngưỡng = quantile (1 − FAR*) của điểm ảnh gallery vs danh tính người khác."""
    rng = np.random.default_rng(1)
    ids = np.repeat([f"P{i}_L" for i in range(10)], 3)
    S = rng.normal(size=(30, 30))
    S = (S + S.T) / 2
    person = np.array([person_of(i) for i in ids])
    thr = _gallery_threshold(S, np.arange(30), ids, person, np.unique(ids), 0.05)
    sc = np.stack([S[:, ids == c].max(1) for c in np.unique(ids)], 1)
    imp = sc[person[:, None] != np.array([person_of(c) for c in np.unique(ids)])[None]]
    assert thr == pytest.approx(np.quantile(imp, 1 - far_star(0.05, 10)))


def test_to_gray():
    g = (np.arange(64 * 48) % 256).astype(np.uint8).reshape(48, 64)
    assert np.array_equal(to_gray(g), g)
    assert np.array_equal(to_gray(np.repeat(g[..., None], 3, -1)), g)              # RGB 3 kênh bằng nhau (Gradio) → xám gốc
    col = np.zeros((4, 4, 3), np.uint8)
    col[..., 0] = 255
    assert to_gray(col).dtype == np.uint8 and to_gray(col).shape == (4, 4)
    assert to_gray(g.astype(np.float32) * 2).max() == 255                          # float → clip


def test_gallery_gia_calibrate_va_nhan_dung(cfg):
    s = synth_system(cfg)
    cal = s.calibrate()
    assert cal["threshold"] is not None and cal["n_ids"] == 6 and cal["n_images"] == 18
    assert cal["stats"]["embedder"][1] > 0 and cal["stats"]["iriscode"][1] > 0
    from iris.pipeline import Template
    for i in (0, 7, 16):                                                            # template = chính ảnh gallery → danh tính đúng, điểm ≫ ngưỡng
        sc = s.scores(Template(s.emb[i], s.code[i], s.mask[i]), cal)
        name, best = top_k(sc, s.ids, 3)[0]
        assert name == s.ids[i] and best > cal["threshold"]
    rng = np.random.default_rng(5)                                                  # template ngẫu nhiên → dưới ngưỡng
    e = rng.normal(size=s.emb.shape[1])
    t = Template((e / np.linalg.norm(e)).astype(np.float32), rng.random((64, 256, 2)) > 0.5, np.ones((64, 256, 2), bool))
    assert top_k(s.scores(t, cal), s.ids, 1)[0][1] < cal["threshold"]


def test_gallery_gia_luu_nap(cfg, tmp_path):
    s = synth_system(cfg)
    f = tmp_path / "sub" / "g.npz"
    s.save(f)
    s2 = synth_system(cfg, n_ids=1, per=1, seed=9).load(f)
    assert s2.ids == s.ids and s2.src == s.src
    for a in ("emb", "code", "mask"):
        assert np.array_equal(getattr(s, a), getattr(s2, a))
    assert s2.calibrate()["threshold"] == pytest.approx(s.calibrate()["threshold"])


def test_gallery_nap_sai_kich_thuoc(cfg, tmp_path):
    s = synth_system(cfg)
    np.savez(tmp_path / "bad.npz", ids=np.array(["a"]), src=np.array(["a"]), emb=np.zeros((1, 7), np.float32),
             code=np.zeros((1, 64, 256, 2), bool), mask=np.zeros((1, 64, 256, 2), bool))
    with pytest.raises(ValueError):
        s.load(tmp_path / "bad.npz")


def test_remove_va_enroll_bien(cfg):
    s = synth_system(cfg)
    with pytest.raises(KeyError):
        s.remove("khong_co")
    s.remove("khong_co", missing_ok=True)
    s.remove("P00_L")
    assert "P00_L" not in s.identities() and len(s.ids) == 15 and s.emb.shape[0] == s.code.shape[0] == 15
    with pytest.raises(ValueError):
        s.enroll("P01_L", [np.zeros((10, 10), np.uint8)])                          # trùng danh tính
    with pytest.raises(ValueError):
        s.enroll("  ", [np.zeros((10, 10), np.uint8)])                             # tên trống


def test_gallery_mot_nguoi_khong_co_nguong(cfg):
    s = synth_system(cfg, n_ids=1)
    assert s.calibrate()["threshold"] is None
    s.clear()
    assert s.calibrate()["threshold"] is None and s.identities() == []


def test_iriscode_hamming_row_khop_gallery_similarity(cfg):
    """Đường 1 ảnh (hamming_row + daugman_score) phải cho đúng điểm của gallery_similarity (đường batch)."""
    s = synth_system(cfg, n_ids=4, per=2)
    tpls = [(c, m) for c, m in zip(s.code, s.mask)]
    n = len(tpls)
    S, _, n_ref = ic.gallery_similarity(tpls, np.arange(1, n), cfg["iriscode"]["shifts"])
    sc, sm = ic.pack_shifts(*tpls[0], cfg["iriscode"]["shifts"])
    gc, gm = s._packed()
    hd, nb = ic.hamming_row(sc, sm, gc[1:], gm[1:])
    np.testing.assert_allclose(ic.daugman_score(hd, nb, n_ref), S[0, 1:], atol=1e-12)


# ---------------------------------------------------------------------------
# Dữ liệu + checkpoint thật
# ---------------------------------------------------------------------------
def need(*paths):
    miss = [str(p) for p in paths if not Path(p).exists()]
    if miss:
        pytest.skip(f"thiếu file: {miss[0]}")


@pytest.fixture(scope="module")
def real(cfg):
    run = resolve(DEFAULT_RUN)
    proc = resolve(cfg["data"]["processed_dir"])
    need(resolve(cfg["segmentation"]["checkpoint"]), run / "best.pth", run / "config.yaml", proc / "report.csv", resolve(cfg["data"]["metadata"]))
    sys_ = IrisSystem(DEFAULT_RUN)
    sys_.cfg["fusion"]["weight"] = 0.5                           # các test dưới kiểm tra chế độ fusion (đường đầy đủ nhất);
    return sys_                                                   # chế độ chỉ cosine (mặc định của demo) có test riêng: test_che_do_cosine_*


@pytest.fixture(scope="module")
def data(cfg, real):
    proc = resolve(cfg["data"]["processed_dir"])
    rep = pd.read_csv(proc / "report.csv").fillna({"fail": ""})
    md = load_metadata(cfg)
    md["stem"] = md.path.map(stem)
    return {"proc": proc, "rep": rep.set_index("stem"), "md": md.set_index("stem")}


def path_of(data, st):
    return data["md"].loc[st, "path"]


def sample_stems(data, ok, n, seed=0):
    r = data["rep"].join(data["md"][["path"]], how="inner")
    r = r[(r.ok.astype(bool) == ok) & r.dataset.eq("thousand")]
    if len(r) < 1:
        pytest.skip("report.csv không có ảnh phù hợp")
    return r.sample(min(n, len(r)), random_state=seed).index.tolist()


def test_process_khop_batch(real, data):
    """Mỗi ảnh: ok / fail / 2 đường tròn / dải + noise (256, 512) giống hệt file .npz của normalize_all."""
    stems = sample_stems(data, True, 5) + sample_stems(data, True, 2, seed=7)
    ds = data["md"].loc[stems, "dataset"].tolist()
    stems += [s for s in data["rep"][data["rep"].dataset == "interval"].query("ok").index[:2] if s in data["md"].index]  # thêm 2 ảnh Interval (320×280)
    for st in stems:
        d = np.load(data["proc"] / f"{st}.npz")
        p = real.process(path_of(data, st))
        assert p.ok == bool(d["ok"]) and p.fail == str(d["fail"])
        np.testing.assert_allclose(p.pupil, d["pupil"], atol=1e-3)
        np.testing.assert_allclose(p.iris, d["iris"], atol=1e-3)
        for k in ("img256", "img512"):
            assert (getattr(p, k) != d[k]).mean() < 1e-3, (st, k)                  # float / GPU có thể lệch ≤ 1 mức xám ở vài pixel
            np.testing.assert_allclose(getattr(p, k).astype(int), d[k].astype(int), atol=1)
        for k in ("noise256", "noise512"):
            assert (getattr(p, k) != d[k]).mean() < 1e-3, (st, k)
        assert p.valid == pytest.approx(float(d["valid"]), abs=1e-4)
        assert p.overlay.shape == (*cv2.imread(str(resolve(path_of(data, st))), 0).shape, 3)


def test_process_nhan_mang_va_duong_dan_nhu_nhau(real, data):
    st = sample_stems(data, True, 1)[0]
    raw = cv2.imread(str(resolve(path_of(data, st))), cv2.IMREAD_GRAYSCALE)
    a, b = real.process(path_of(data, st)), real.process(np.repeat(raw[..., None], 3, -1))   # mảng RGB như Gradio
    assert a.ok and b.ok and np.array_equal(a.img512, b.img512) and np.array_equal(a.noise512, b.noise512)


def test_embedding_khop_batch(real, data):
    """Cùng batch 1 → trùng đến sai số float; batch lớn (cuDNN chọn kernel khác) lệch ~4e-4 mỗi chiều, cosine ≈ 1."""
    stems = sample_stems(data, True, 4)
    mk = lambda bs: {**real.cfg, "embedder": {**real.cfg["embedder"], "train": {**real.cfg["embedder"]["train"], "num_workers": 0, "batch_size": bs}}}
    E1, E4 = (batch_embed(real.emb_model, mk(bs), stems, real.device)[0] for bs in (1, 4))
    for st, e1, e4 in zip(stems, E1, E4):
        p = real.process(path_of(data, st))
        e = real.embed(p.img512, p.noise512)
        np.testing.assert_allclose(e, e1, atol=1e-5)
        assert float(e @ e4) > 0.9999
        np.testing.assert_allclose(np.linalg.norm(e), 1, atol=1e-5)


def test_iriscode_khop_batch(real, data):
    stems = sample_stems(data, True, 3)
    c = real.cfg["iriscode"]
    ref = ic.templates_from_npz([data["proc"] / f"{s}.npz" for s in stems], c["wavelength"], c["specular"], c["sigma_on_f"], c["width"])
    for st, (code, mask) in zip(stems, ref):
        t = real.encode(real.process(path_of(data, st)))
        assert np.array_equal(t.code, code) and np.array_equal(t.mask, mask)


@pytest.fixture(scope="module")
def mini(cfg, real, data, tmp_path_factory):
    """Gallery nhỏ: 8 mắt Thousand test (4 người × 2 mắt), 5 ảnh gallery mỗi mắt; lưu ra file để các test nạp lại."""
    items = eval_items(load_metadata(cfg), "thousand", "test", False, cfg["split"]["gallery_per_eye"]["thousand"])
    subs = sorted(items.subject.unique())[:8]
    enr, strangers = subs[:4], subs[4:]
    real.clear()
    for cls, d in items[items.subject.isin(enr) & (items.role == "gallery")].groupby("cls"):
        real.enroll(cls, d.path.tolist())
    f = tmp_path_factory.mktemp("g") / "mini.npz"
    real.save(f)
    probe = items[items.role == "probe"]
    return {"file": f, "genuine": probe[probe.subject.isin(enr)], "strangers": probe[probe.subject.isin(strangers)]}


@pytest.fixture
def gal(real, mini):
    real.clear()
    real.load(mini["file"])
    yield real
    real.clear()


def test_nhan_dung_dung_mat(gal, mini):
    g = mini["genuine"]
    hit = tot = 0
    for _, r in g.groupby("cls").head(2).iterrows():                               # 2 probe mỗi mắt
        res = gal.identify(r.path)
        if res.processed.ok:
            tot += 1
            hit += res.accepted and res.identity == r.cls
            assert res.candidates[0][0] == res.identity or not res.accepted
            assert [s for _, s in res.candidates] == sorted((s for _, s in res.candidates), reverse=True)
    assert tot >= 8 and hit >= tot - 1                                             # cho phép 1 ca khó (kính / mí)


def test_nguoi_la_bi_tu_choi(gal, mini):
    thr = gal.calibrate()["threshold"]
    rej = tot = 0
    for _, r in mini["strangers"].groupby("cls").head(2).iterrows():
        res = gal.identify(r.path)
        if res.processed.ok:
            tot += 1
            rej += (not res.accepted) and res.identity is None
            assert res.threshold == pytest.approx(thr) and res.reason == ""
    assert tot >= 8 and rej == tot


def test_anh_truot_qc_bao_ro_ly_do(gal, data):
    st = sample_stems(data, False, 1)
    if not st or not data["md"].loc[st[0], "dataset"] == "thousand":
        pytest.skip("không có ảnh QC trượt")
    st = st[0]
    res = gal.identify(path_of(data, st))
    assert not res.accepted and res.identity is None and res.candidates == []
    assert res.reason.startswith("QC trượt") and data["rep"].loc[st, "fail"] in res.reason
    p = gal.process(path_of(data, st))
    assert not p.ok and p.fail == data["rep"].loc[st, "fail"] and p.img512 is None
    with pytest.raises(ValueError):
        gal.encode(p)
    r = gal.enroll("loi_qc", [path_of(data, st)])                                  # đăng ký toàn ảnh lỗi → không thêm gì
    assert r.n_ok == 0 and r.failures == [(0, data["rep"].loc[st, "fail"])] and "loi_qc" not in gal.identities()


def test_gallery_that_luu_nap_cho_ket_qua_nhu_cu(real, gal, mini):
    g = mini["genuine"].iloc[0]
    a = gal.identify(g.path)
    real.save(mini["file"].parent / "again.npz")
    real.clear()
    real.load(mini["file"].parent / "again.npz")
    b = real.identify(g.path)
    assert a.accepted == b.accepted and a.identity == b.identity and a.score == pytest.approx(b.score)


def test_gallery_trong_va_mot_nguoi(real, data):
    real.clear()
    st = sample_stems(data, True, 1)[0]
    r = real.identify(path_of(data, st))
    assert not r.accepted and r.reason == "gallery trống" and r.candidates == []
    real.enroll("chi_mot", [path_of(data, st)])
    r = real.identify(path_of(data, st))
    assert not r.accepted and "≥ 2" in r.reason
    real.clear()


def test_enroll_trung_va_thay_the(gal, data):
    st = sample_stems(data, True, 2)
    n0 = len(gal.ids)
    with pytest.raises(ValueError):
        gal.enroll(gal.identities()[0], [path_of(data, st[0])])
    assert len(gal.ids) == n0                                                      # lỗi không làm đổi gallery
    r = gal.enroll("S5000_L", [path_of(data, st[0])], replace=True) if "S5000_L" in gal.ids else None
    gal.enroll("moi", [path_of(data, s) for s in st])
    assert gal.ids.count("moi") == 2 and len(gal.ids) == n0 + 2
    gal.enroll("moi", [path_of(data, st[0])], replace=True)
    assert gal.ids.count("moi") == 1 and len(gal.ids) == n0 + 1
    gal.remove("moi")
    assert "moi" not in gal.ids
    with pytest.raises(KeyError):
        gal.remove("moi")
    del r


def test_enroll_cap_nhat_nguong(gal, data):
    """Thêm người → K tăng → ngưỡng đổi (tính lại từ gallery); xoá lại → về đúng giá trị cũ."""
    t0 = gal.calibrate()["threshold"]
    gal.enroll("moi", [path_of(data, s) for s in sample_stems(data, True, 3)])
    assert gal.calibrate()["threshold"] != t0
    gal.remove("moi")
    assert gal.calibrate()["threshold"] == pytest.approx(t0)


# ---------------------------------------------------------------------------
# Ảnh mẫu của demo (configs/demo_samples.yaml)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def samples(real):
    smp = load_demo_samples()
    if smp is None:
        pytest.skip("chưa có configs/demo_samples.yaml (python scripts/demo_cli.py build-gallery)")
    return smp


def test_anh_mau_ton_tai_va_du_loai(samples):
    cases = [x["case"] for x in samples["samples"]]
    for x in samples["samples"] + [{"path": p} for p in samples["enroll"]["images"] + samples["enroll_probe"]]:
        if not resolve(x["path"]).exists():
            pytest.skip(f"thiếu ảnh dữ liệu: {x['path']}")                       # dữ liệu CASIA không nằm trong repo
    assert {"genuine", "stranger", "qc_fail"} <= set(cases)
    assert cases.count("genuine") >= 4 and cases.count("stranger") >= 3
    if samples["gallery"].get("n_interval", 0) > 0:                               # repo DL mặc định không đăng ký Interval
        assert cases.count("interval") >= 2
    assert len({x["path"] for x in samples["samples"]}) == len(cases)            # không trùng ảnh
    assert not any(str(resolve(x["path"])).startswith(str(resolve("."))) for x in samples["samples"])   # ảnh không nằm trong repo v2/


@pytest.fixture(scope="module")
def demo_gal(real, samples, tmp_path_factory):
    """Dựng lại đúng gallery demo (cùng tham số lưu trong file mẫu), không ghi vào demo/."""
    g = samples["gallery"]
    build_demo_gallery(real, g["n_subjects"], g["seed"], g["n_interval"], out=None)
    yield real
    real.clear()


def test_anh_mau_dung_quyet_dinh(demo_gal, samples):
    for x in samples["samples"]:
        if not resolve(x["path"]).exists():
            pytest.skip(f"thiếu ảnh dữ liệu: {x['path']}")
        r = demo_gal.identify(x["path"])
        if x["expect"] == "accept":
            assert r.accepted and r.identity == x["identity"], x
        elif x["expect"] == "reject":
            assert not r.accepted and r.identity is None, x
        elif x["expect"] == "fail":
            assert not r.processed.ok and r.reason.startswith("QC trượt"), x


def test_anh_mau_enroll_roi_nhan_dung(demo_gal, samples):
    e = samples["enroll"]
    if not samples["enroll_probe"]:
        pytest.skip("không có ảnh probe cho mẫu enroll")
    r = demo_gal.enroll(e["name"], e["images"])
    assert r.n_ok >= 1
    res = demo_gal.identify(samples["enroll_probe"][0])
    assert res.processed.ok and res.candidates[0][0] == e["name"]


# ---------------------------------------------------------------------------
# Bảng QC, nhãn thật, chọn ảnh ngẫu nhiên, so quyết định với nhãn thật (thuần, không cần model)
# ---------------------------------------------------------------------------
def test_qc_rows_theo_config(cfg):
    good = dict(n_pupil=200, n_left=21, n_right=21, res_pupil=0.5, ratio=0.4, offset=0.05, spill=0.02, valid=0.8)
    rows = qc_rows(good, "", cfg)
    assert [r["status"] for r in rows] == ["pass"] * 8
    qc, fc = cfg["qc"], cfg["fit"]
    lim = " ".join(r["limit"] for r in rows)
    for v in (fc["min_points"], fc["min_arc_points"], qc["max_residual_px"], qc["ratio_min"], qc["ratio_max"], qc["max_center_offset"], qc["max_spill"], qc["min_valid_iris"]):
        assert str(v) in lim                                                       # giới hạn lấy từ config, không gõ cứng
    bad = {**good, "res_pupil": qc["max_residual_px"] + 1, "valid": qc["min_valid_iris"] - 0.1, "ratio": qc["ratio_max"] + 0.1}
    st = {r["check"]: r["status"] for r in qc_rows(bad, "residual", cfg)}
    assert [k for k, v in st.items() if v == "fail"] == ["Residual pupil (px)", "Tỉ lệ r_pupil / r_iris", "Vùng iris dùng được"]
    early = {r["check"]: r["status"] for r in qc_rows({"n_pupil": 3}, "pupil_points", cfg)}   # trượt sớm → các bước sau skipped
    assert early["Điểm biên pupil"] == "fail" and early["Spill (mask iris ngoài vòng)"] == "skipped"
    assert qc_rows({}, "no_pupil", cfg)[0]["status"] == "fail"


def pool_system(cfg, ids):
    """Hệ thống giả chỉ có gallery (ids + src thật từ metadata) để thử chọn ảnh / nhãn thật."""
    need(resolve(cfg["data"]["metadata"]))
    s = synth_system(cfg)
    pool = eval_pool(s)
    s.ids, s.src = [], []
    for cid in ids:
        for pth in pool[pool.class_id == cid].path.head(2 if cid.startswith("S1") else 5):
            s.ids.append(cid), s.src.append(pth)
    s.emb, s.code, s.mask = s.emb[:0], s.code[:0], s.mask[:0]
    return s


def test_random_probe_khong_bao_gio_la_anh_gallery(cfg):
    s = pool_system(cfg, ["S5003_L", "S5003_R", "S1005_L"])
    gal = {Path(p).stem for p in s.src}
    import random
    rng = random.Random(0)
    for scope in ("any", "enrolled", "strangers"):
        for ds in ("any", "thousand", "interval"):
            for _ in range(60):
                p = random_probe(s, scope, ds, rng)
                if p is None:                                                      # S1005_L chỉ có 2 ảnh, cả 2 đã vào gallery
                    assert (scope, ds) == ("enrolled", "interval")
                    break
                assert Path(p).stem not in gal and p in set(eval_pool(s).path)
                t = ground_truth(s, p)
                assert t["enrolled"] == (scope == "enrolled") if scope != "any" else True
                assert t["enrolled"] == (t["cls"] in s.ids) and not t["in_gallery"]
                assert ds == "any" or t["dataset"] == ds
    # người đã đăng ký vẫn có ảnh khác ngoài gallery để thử
    assert {ground_truth(s, random_probe(s, "enrolled", "any", rng))["cls"] for _ in range(80)} <= set(s.ids)


def test_random_probe_het_anh_tra_none(cfg):
    s = pool_system(cfg, ["S5003_L"])
    pool = eval_pool(s)
    s.ids = s.ids  # gallery chỉ S5003_L; strangers + dataset interval vẫn còn
    assert random_probe(s, "strangers", "interval") is not None
    s.ids, s.src = [], []
    assert random_probe(s, "enrolled", "any") is None                              # gallery trống → không có "đã đăng ký"
    assert len(pool) > 0


def test_nhan_that_dung(cfg):
    s = pool_system(cfg, ["S5003_L", "S1005_R"])
    pool = eval_pool(s)
    gpath = s.src[0]                                                               # ảnh trong gallery
    t = ground_truth(s, gpath)
    assert t["in_gallery"] and t["enrolled"] and t["cls"] == "S5003_L" and t["dataset"] == "thousand" and t["n_gallery"] == 5
    other = pool[(pool.class_id == "S5003_L") & ~pool.path.isin(s.src)].path.iloc[0]
    t = ground_truth(s, other)
    assert t["enrolled"] and not t["in_gallery"] and t["subject"] == "S5003" and t["eye"] == "L"
    t = ground_truth(s, pool[pool.class_id == "S5003_R"].path.iloc[0])             # mắt kia của người đã đăng ký = danh tính khác → người lạ
    assert not t["enrolled"] and t["subject"] == "S5003"
    t = ground_truth(s, pool[pool.dataset == "interval"].path.iloc[0])
    assert t["dataset"] == "interval"
    assert ground_truth(s, "/tmp/anh_tu_tai_len.jpg") is None and ground_truth(s, "") is None
    assert ground_truth(s, str(resolve(other)))["stem"] == Path(other).stem        # đường dẫn tuyệt đối vẫn tra được theo tên file


def fake_result(accepted, identity=None, qc_ok=True):
    p = Processed(ok=qc_ok, fail="" if qc_ok else "iris_arc")
    return IdentifyResult(accepted, identity, 1.0, 0.5, [("x", 1.0)] if qc_ok else [], "" if qc_ok else "QC trượt: iris_arc", p)


def test_judge_cac_truong_hop():
    enr, stranger = {"enrolled": True, "cls": "A_L"}, {"enrolled": False, "cls": "B_L"}
    assert judge(enr, fake_result(True, "A_L"))[0] == "correct_accept"
    assert judge(enr, fake_result(True, "C_L"))[0] == "misid"
    assert judge(enr, fake_result(False))[0] == "false_reject"
    assert judge(stranger, fake_result(False))[0] == "correct_reject"
    assert judge(stranger, fake_result(True, "A_L"))[0] == "false_accept"
    assert judge(enr, fake_result(False, qc_ok=False))[0] == judge(stranger, fake_result(False, qc_ok=False))[0] == "qc_fail"
    assert judge(None, fake_result(True, "A_L"))[0] == "unknown"


def test_viz_hinh_cung_co_khung():
    img = np.random.default_rng(0).integers(0, 255, (64, 512), dtype=np.uint8)
    noise = np.zeros((64, 512), bool)
    noise[:, :100] = True
    assert viz.strip(img).shape == (128, 1024, 3) and viz.noise_view(noise).shape == (128, 1024, 3)
    assert viz.noise_view(noise)[0, 0, 0] == 0 and viz.noise_view(noise)[0, -1, 0] == 255
    assert viz.canvas(img).shape == (viz.H, viz.W, 3) and viz.canvas(np.zeros((280, 320), np.uint8)).shape == (viz.H, viz.W, 3)
    code = np.random.default_rng(1).random((64, 256, 2)) > 0.5
    v = viz.code_view(code, np.ones_like(code))
    assert v.shape == (256, 512, 3) and set(np.unique(v)) == {0, 255}
    assert (viz.code_view(code, np.zeros_like(code)) == 110).all()                 # che hết → xám
    assert viz.emb_view(np.random.default_rng(2).normal(size=512)).shape[:2] == (224, 448)
    assert viz.cells_view(img, noise, 32).shape == (128, 1024, 3)
    d = [{"identity": f"P{i}", "fused": 5.0 - i} for i in range(5)]
    assert viz.match_plot(d, 3.0).shape == (320, 600, 3)


# ---------------------------------------------------------------------------
# Số liệu trung gian trên ảnh thật
# ---------------------------------------------------------------------------
def test_trung_gian_cua_process(real, data, cfg):
    st = sample_stems(data, True, 1)[0]
    p = real.process(path_of(data, st))
    h, w = p.gray.shape
    assert p.enh.shape == p.cls.shape == (h, w) and set(np.unique(p.cls)) <= {0, 1, 2}
    assert set(p.ms) == {"clahe", "segment", "fit", "normalize"} and all(v >= 0 for v in p.ms.values())
    for k in ("pupil_pts", "pupil_keep", "iris_pts", "iris_side", "iris_keep"):
        assert k in p.fit
    assert p.fit["pupil_pts"].shape[1] == 2 and len(p.fit["pupil_pts"]) == p.metrics["n_pupil"] == len(p.fit["pupil_keep"])
    assert p.metrics["n_left"] == int((p.fit["iris_keep"] & (p.fit["iris_side"] == 1)).sum())
    assert [r["status"] for r in p.qc] == ["pass"] * 8 and p.metrics["valid"] == pytest.approx(p.valid)
    for q, v in zip(p.qc[1:], ("n_pupil", "min_arc", "res_pupil", "ratio", "offset", "spill", "valid")):
        if v != "min_arc":
            assert float(q["value"]) == pytest.approx(p.metrics[v], abs=5e-4 + 5e-4 * abs(p.metrics[v]))
    rep = data["rep"].loc[st]                                                      # số liệu QC khớp report.csv của batch
    for k in ("res_pupil", "ratio", "offset", "spill", "valid"):
        assert p.metrics[k] == pytest.approx(float(rep[k]), abs=1e-4)
    for im in (viz.seg_overlay(p), viz.class_map(p), viz.fit_view(p), viz.grid_view(p)):
        assert im.shape == (viz.H, viz.W, 3) and im.dtype == np.uint8


def test_qc_that_bai_co_hang_fail(real, data):
    st = sample_stems(data, False, 1)
    if not st:
        pytest.skip("không có ảnh QC trượt")
    p = real.process(path_of(data, st[0]))
    assert not p.ok and any(q["status"] == "fail" for q in p.qc) and p.img512 is None
    assert viz.fit_view(p).shape == (viz.H, viz.W, 3)                              # vẫn vẽ được phần fit có sẵn


def test_chi_tiet_so_khop_khop_quyet_dinh(gal, mini):
    w = gal.cfg["fusion"]["weight"]
    for _, r in mini["genuine"].groupby("cls").head(1).head(4).iterrows():
        res = gal.identify(r.path, k=5)
        if not res.processed.ok:
            continue
        c, d = res.calibration, res.details
        assert c["K"] == len(gal.identities()) and c["far_star"] == pytest.approx(far_star(c["fpir"], c["K"])) and c["threshold"] == res.threshold
        assert [x["identity"] for x in d] == [n for n, _ in res.candidates] and d[0]["fused"] == pytest.approx(res.score)
        assert [x["fused"] for x in d] == sorted((x["fused"] for x in d), reverse=True)
        for x in d:
            (mu_e, sd_e), (mu_i, sd_i) = c["stats"]["embedder"], c["stats"]["iriscode"]
            assert x["z_emb"] == pytest.approx((x["cos"] - mu_e) / sd_e, rel=1e-6) and x["z_ic"] == pytest.approx((x["s_ic"] - mu_i) / sd_i, rel=1e-6)
            assert x["fused"] == pytest.approx(w * x["z_emb"] + (1 - w) * x["z_ic"], rel=1e-6)
            assert -1 <= x["cos"] <= 1 and 0 <= x["hd"] <= 1 and abs(x["shift"]) <= gal.cfg["iriscode"]["shifts"]
        assert res.accepted == (d[0]["fused"] >= c["threshold"])                   # quyết định đúng với số liệu hiển thị
        assert res.template.emb.shape == (512,) and res.template.ms.keys() == {"embedder", "iriscode"}
        assert {"clahe", "segment", "fit", "normalize", "match", "total"} <= set(res.ms)


# ---------------------------------------------------------------------------
# Đường nhanh (GPU, tăng dần, cache) phải bằng đường cũ
# ---------------------------------------------------------------------------
def reference_calibration(s, fpir=0.01):
    """Đường cũ: gallery_similarity (numpy) + harness — để so với IrisSystem.calibrate (ma trận GPU)."""
    from iris.eval.harness import _gallery_threshold, gallery_impostor_stats
    persons = np.array([person_of(i) for i in s.ids])
    gal = np.arange(len(s.ids))
    S_ic, _, n_ref = ic.gallery_similarity(list(zip(s.code, s.mask)), gal, s.cfg["iriscode"]["shifts"], s.n_ref)
    S = {"embedder": s.emb @ s.emb.T, "iriscode": S_ic[:, gal]}
    items = pd.DataFrame({"subject": persons, "cls": s.ids, "role": "gallery"})
    stats = {k: gallery_impostor_stats(S[k], items) for k in S}
    F = fuse(S["embedder"], S["iriscode"], stats, s.cfg["fusion"]["weight"])
    return {"threshold": _gallery_threshold(F, gal, np.array(s.ids), persons, np.unique(s.ids), fpir), "stats": stats, "n_ref": n_ref}


def test_hamming_matrix_bang_hamming_row():
    rng = np.random.default_rng(0)
    code, mask = rng.random((20, 64, 256, 2)) > 0.5, rng.random((20, 64, 256, 2)) > 0.15
    HD, NB, K = ic.hamming_matrix(code, mask, code[:13], mask[:13], 10, chunk=7)          # chunk nhỏ → thử chia lô
    sh = [ic.pack_shifts(c, m, 10) for c, m in zip(code, mask)]
    gc, gm = ic.pack_gallery(code[:13], mask[:13])
    for i in range(20):
        hd, nb, k = ic.hamming_row(sh[i][0], sh[i][1], gc, gm, return_shift=True)
        np.testing.assert_allclose(HD[i], hd, atol=1e-12)
        assert np.array_equal(NB[i], nb) and np.array_equal(K[i], k)


def test_pack_gallery_va_encode_strips_khop_tung_anh(cfg):
    rng = np.random.default_rng(1)
    code, mask = rng.random((3, 64, 256, 2)) > 0.5, rng.random((3, 64, 256, 2)) > 0.2
    gc, gm = ic.pack_gallery(code, mask)
    for i in range(3):
        pc, pm = ic.pack_shifts(code[i], mask[i], 0)
        assert np.array_equal(gc[i], pc[0]) and np.array_equal(gm[i], pm[0])
    imgs = rng.integers(0, 255, (4, 64, 256), dtype=np.uint8)
    noises = rng.random((4, 64, 256)) > 0.8
    c = cfg["iriscode"]
    bc, bm = ic.encode_strips(imgs, noises, c["wavelength"], c["specular"], c["sigma_on_f"])
    for i in range(4):
        oc, om = ic.encode_strip(imgs[i], noises[i], c["wavelength"], c["specular"], c["sigma_on_f"])
        assert np.array_equal(bc[i], oc) and np.array_equal(bm[i], om)


def test_calibrate_nhanh_bang_cu(cfg):
    s = synth_system(cfg, n_ids=7, per=3, full_mask=False)
    ref, cal = reference_calibration(s), s.calibrate()
    assert cal["threshold"] == pytest.approx(ref["threshold"], abs=1e-6) and cal["n_ref"] == ref["n_ref"]
    for k in ref["stats"]:
        np.testing.assert_allclose(cal["stats"][k], ref["stats"][k], atol=1e-9)
    S_ic, _, _ = ic.gallery_similarity(list(zip(s.code, s.mask)), np.arange(len(s.ids)), cfg["iriscode"]["shifts"], None)
    np.testing.assert_allclose(ic.daugman_score(s._hd, s._nb, ref["n_ref"]), S_ic[:, :len(s.ids)], atol=1e-6)


def test_diem_identify_nhanh_bang_cu(cfg):
    """scores() của 1 ảnh = cột tương ứng của đường batch (gallery_similarity); quyết định giống hệt."""
    from iris.pipeline import Template
    s = synth_system(cfg, n_ids=6, per=3, full_mask=False)
    cal = s.calibrate()
    rng = np.random.default_rng(3)
    for i in (0, 4, 9, 15):
        flip = rng.random(s.code[i].shape) < 0.12
        e = s.emb[i] + 0.05 * rng.normal(size=s.emb.shape[1]).astype(np.float32)
        t = Template(e / np.linalg.norm(e), s.code[i] ^ flip, s.mask[i])
        d = s.scores(t, cal, detail=True)
        G = len(s.ids)
        S, _, _ = ic.gallery_similarity([(t.code, t.mask)] + list(zip(s.code, s.mask)), np.arange(1, G + 1), cfg["iriscode"]["shifts"], cal["n_ref"])
        np.testing.assert_allclose(d["s_ic"], S[0, 1:G + 1], atol=1e-6)
        ref = fuse(s.emb @ t.emb, S[0, 1:G + 1], cal["stats"], cfg["fusion"]["weight"])
        np.testing.assert_allclose(d["fused"], ref, atol=1e-5)
        assert top_k(d["fused"], s.ids, 1)[0][0] == top_k(ref, s.ids, 1)[0][0] == s.ids[i]
        assert (d["fused"].max() >= cal["threshold"]) == (ref.max() >= cal["threshold"])


def test_them_tung_phan_bang_tinh_lai_toan_bo(cfg):
    """Thêm / xoá người chỉ tính hàng + cột mới nhưng ma trận cặp phải giống hệt tính lại từ đầu."""
    full = synth_system(cfg, n_ids=8, per=3, full_mask=False)
    part = synth_system(cfg, n_ids=8, per=3, full_mask=False)
    n0 = 15
    all_ = (part.ids, part.src, part.emb, part.code, part.mask)
    part.ids, part.src, part.emb, part.code, part.mask = (all_[0][:n0], all_[1][:n0], all_[2][:n0], all_[3][:n0], all_[4][:n0])
    part._cache = {}
    part._pairs()
    assert part._hd.shape == (n0, n0)
    part.ids, part.src, part.emb, part.code, part.mask = all_                            # "đăng ký thêm" 9 ảnh
    part._cache = {}
    t_full = full.calibrate()
    t_part = part.calibrate()
    assert np.array_equal(part._hd, full._hd) and np.array_equal(part._nb, full._nb)
    assert t_part["threshold"] == t_full["threshold"]
    part.remove("P03_L")                                                                  # xoá → cắt hàng / cột, vẫn bằng tính lại
    fresh = synth_system(cfg, n_ids=8, per=3, full_mask=False)
    fresh.remove("P03_L")
    fresh._hd = fresh._nb = None
    assert np.array_equal(part._hd, fresh.calibrate() and fresh._hd) and part.calibrate()["threshold"] == fresh.calibrate()["threshold"]


def test_tien_do_calibrate_tang_dan_trong_0_1(cfg):
    s = synth_system(cfg, n_ids=6, per=3)
    seen = []
    s.calibrate(progress=lambda f, m="": seen.append(f))
    assert seen and all(0 <= f <= 1 for f in seen) and seen == sorted(seen) and seen[-1] == pytest.approx(1.0)
    seen.clear()
    s.calibrate(progress=lambda f, m="": seen.append(f))                                  # đã có → không tính lại
    assert seen == []


def test_luu_nap_giu_ma_tran_cap(cfg, tmp_path):
    s = synth_system(cfg, n_ids=5, per=2, full_mask=False)
    thr = s.calibrate()["threshold"]
    s.save(tmp_path / "g.npz")
    s2 = synth_system(cfg, n_ids=1, per=1, seed=7).load(tmp_path / "g.npz")
    assert s2._hd is not None and np.array_equal(s2._hd, s._hd) and np.array_equal(s2._nb, s._nb)
    assert "không tính lại" in s2.source and s2.calibrate()["threshold"] == thr
    d = dict(np.load(tmp_path / "g.npz"))
    d["shifts"] = np.array(3)                                                             # file lưu với tham số IrisCode khác → bỏ ma trận, tính lại
    np.savez(tmp_path / "g2.npz", **d)
    s3 = synth_system(cfg, n_ids=1, per=1, seed=7).load(tmp_path / "g2.npz")
    assert s3._hd is None and s3.calibrate()["threshold"] == pytest.approx(thr, abs=1e-9)


def test_cache_bang_chay_truc_tiep(real, data, cfg):
    """Đăng ký ảnh dataset qua cache processed/ cho cùng template với chạy lại pipeline (IrisCode đúng từng bit, embedding lệch cuDNN)."""
    items = eval_items(load_metadata(cfg), "thousand", "test", False, 5)
    d = items[items.role == "gallery"]
    groups = {c: g.path.head(2).tolist() for c, g in list(d.groupby("cls"))[:4]}
    groups["S1099_X"] = []                                                                # danh tính không có ảnh → n_ok = 0
    real.clear()
    fast = real.enroll_many(groups, cache=True)
    a = (list(real.ids), real.emb.copy(), real.code.copy(), real.mask.copy(), real.source)
    ta = real.calibrate()
    real.clear()
    slow = real.enroll_many(groups, cache=False)
    assert "8 ảnh lấy từ cache" in a[4] and "0 ảnh lấy từ cache" in real.source
    assert [r.n_ok for r in fast] == [r.n_ok for r in slow] and fast[-1].n_ok == 0
    assert a[0] == real.ids and np.array_equal(a[2], real.code) and np.array_equal(a[3], real.mask)
    np.testing.assert_allclose(a[1], real.emb, atol=2e-3)
    assert (a[1] * real.emb).sum(1).min() > 0.9999
    tb = real.calibrate()
    assert ta["threshold"] == pytest.approx(tb["threshold"], abs=0.05)
    real.clear()


def test_dang_ky_tang_dan_that(real, data, cfg):
    items = eval_items(load_metadata(cfg), "thousand", "test", False, 5)
    d = items[items.role == "gallery"]
    gs = {c: g.path.head(3).tolist() for c, g in list(d.groupby("cls"))[:6]}
    names = list(gs)
    real.clear()
    real.enroll_many(gs, cache=True)
    cal_full = real.calibrate()
    full = (real._hd, cal_full)
    real.clear()
    real.enroll_many({n: gs[n] for n in names[:4]}, cache=True)
    real.calibrate()
    real.enroll_many({n: gs[n] for n in names[4:]}, cache=True)                           # thêm 2 danh tính vào gallery đã hiệu chỉnh
    thr = real.calibrate()["threshold"]                                                   # tính hàng / cột của 6 ảnh mới
    assert np.array_equal(real._hd, full[0])                                              # HD chỉ phụ thuộc IrisCode → giống hệt tính lại
    assert thr == pytest.approx(full[1]["threshold"], abs=5e-3)   # embedding lệch cuDNN do lô khác cỡ
    assert "thêm:" in real.source
    real.clear()


# ---------------------------------------------------------------------------
# Chế độ chỉ embedder (fusion.weight = 1, mặc định của models/arciris_ft): điểm = cosine, không tính cặp IrisCode
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cos_sys(real):
    s = IrisSystem(DEFAULT_RUN)
    assert not s.fusion and s.cfg["fusion"]["weight"] == 1.0
    return s


def test_che_do_cosine_nhan_dung_va_luu_nap(cos_sys, mini, tmp_path):
    cos_sys.clear()
    cos_sys.load(mini["file"])
    cal = cos_sys.calibrate()
    assert set(cal["stats"]) == {"embedder"} and -1 < cal["threshold"] < 1
    r = mini["genuine"].groupby("cls").head(1).iloc[0]
    res = cos_sys.identify(r.path)
    d = res.details[0]
    assert set(d) >= {"cos", "z_emb", "fused"} and "hd" not in d and d["fused"] == pytest.approx(d["cos"])
    assert res.score == pytest.approx(d["cos"]) and (res.accepted == (res.score >= cal["threshold"]))
    f = tmp_path / "g.npz"
    cos_sys.save(f)
    assert "hd" not in np.load(f).files
    t = cos_sys.calibrate()["threshold"]
    cos_sys.clear(); cos_sys.load(f)
    assert cos_sys.calibrate()["threshold"] == pytest.approx(t)
    cos_sys.clear()
