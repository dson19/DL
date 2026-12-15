import numpy as np
import pandas as pd

from iris.eval.harness import evaluate


def make_items(n_persons=8, per_eye=5):
    rows = []
    for p in range(n_persons):
        for eye in "LR":
            for i in range(per_eye):
                rows.append(dict(subject=f"{p:03d}", cls=f"{p:03d}_{eye}", role="gallery" if i < 2 else "probe"))
    return pd.DataFrame(rows)


def perfect_scores(items):
    same = items.cls.to_numpy()[:, None] == items.cls.to_numpy()[None]
    return np.where(same, 0.9, 0.1)


def run(S, items, ok=None):
    return evaluate(S, items, ok, n_strangers=2, n_splits=3, bootstrap=20)


def test_diem_hoan_hao():
    items = make_items()
    r = run(perfect_scores(items), items)
    assert r["closed_set"]["rank1"] == 1.0
    for v in r["open_set"]["operating_points"].values():
        assert v["fnir"]["mean"] == 0.0


def test_probe_hong_tinh_vao_fnir():
    items = make_items()
    ok = np.ones(len(items), bool)
    ok[np.flatnonzero(items.role == "probe")[:3]] = False
    r = run(perfect_scores(items), items, ok)
    assert r["fta"] > 0
    assert r["closed_set"]["rank1"] < 1.0


def test_mat_mat_het_gallery_la_fte():
    items = make_items()
    ok = ~((items.cls == "000_L") & (items.role == "gallery")).to_numpy()
    r = run(perfect_scores(items), items, ok)
    assert r["fte"] == 1 / 16
    assert r["closed_set"]["rank1"] < 1.0                  # probe của mắt đó không thể nhận đúng


def test_diem_ngau_nhien_te_hon():
    items = make_items()
    rng = np.random.default_rng(0)
    r = run(rng.random((len(items), len(items))), items)
    assert r["closed_set"]["rank1"] < 0.5


def test_hieu_chinh_nguong_bang_gallery():
    items = make_items(n_persons=12)
    rng = np.random.default_rng(1)
    S = rng.normal(0.3, 0.05, (len(items), len(items)))
    same = items.cls.to_numpy()[:, None] == items.cls.to_numpy()[None]
    S[same] = 0.9
    r = evaluate(S, items, n_strangers=3, n_splits=3, bootstrap=10, calibrate_gallery=True)
    cal = r["gallery_calibrated"]["fpir_0.05"]
    assert 0.3 < cal["threshold"]["mean"] < 0.9 and cal["fnir"]["mean"] == 0.0
