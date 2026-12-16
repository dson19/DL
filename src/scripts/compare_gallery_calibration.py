"""So sánh hai ngưỡng ArcIris fine-tune trên cùng split, không đổi harness.
Từ gốc repo: python src/scripts/compare_gallery_calibration.py
"""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iris.config import load_config, resolve
from iris.eval.harness import SEED, _fpir_fnir, _gallery_threshold, _id_scores, evaluate
from iris.eval.protocol import eval_items, load_metadata, stem

TARGET = 0.01


def compare(cfg, split):
    key = "val" if split == "val" else "thousand_test"
    hc = cfg["harness"]
    n_unknown = hc["strangers"]["thousand_" + split]
    it = eval_items(load_metadata(cfg), "thousand", split,
                    gallery_per_eye=cfg["split"]["gallery_per_eye"]["thousand"])
    qc = pd.read_csv(resolve(cfg["data"]["processed_dir"]) / "report.csv").set_index("stem")
    ok = qc.loc[it.path.map(stem), "ok"].to_numpy(dtype=bool)
    scores = np.load(resolve(f"runs/embed_fixed/scores/{key}_ft.npy"), mmap_mode="r")
    assert scores.shape == (len(it), len(it))
    cls, person = it.cls.to_numpy(str), it.subject.to_numpy(str)
    gal = it.role.to_numpy() == "gallery"
    rng = random.Random(SEED)
    rows = []
    for i in range(hc["n_splits"]):
        people = sorted(set(person))
        rng.shuffle(people)
        unknown = np.isin(person, people[:n_unknown])
        g = np.flatnonzero(gal & ok & ~unknown)
        ids, first = np.unique(cls[g], return_index=True)
        baseline = _gallery_threshold(scores, g, cls, person, ids, TARGET)
        pseudo = _id_scores(scores, g, g, cls[g], ids)
        # Loại cả hai mắt của chủ ảnh trước khi lấy max.
        pseudo[person[g, None] == person[g[first]][None, :]] = -np.inf
        maxima = pseudo.max(axis=1)
        assert np.isfinite(maxima).all()
        empirical = np.quantile(maxima, 1 - TARGET, method="linear")

        e, u = np.flatnonzero(~gal & ~unknown), np.flatnonzero(unknown)
        se = _id_scores(scores, e, g, cls[g], ids)
        se[~ok[e]] = -np.inf
        su = _id_scores(scores, u, g, cls[g], ids).max(axis=1)
        su[~ok[u]] = -np.inf
        sp = dict(top=se.max(axis=1), correct=(ids[se.argmax(axis=1)] == cls[e]) & ok[e], stranger=su)
        lo, hi = sorted((baseline, empirical))
        # Chỉ probe có điểm trong [lo, hi) mới đổi quyết định.
        changed = sum(int(((a >= lo) & (a < hi)).sum()) for a in (sp["top"], su))
        for method, t in (("independence", baseline), ("empirical_max", empirical)):
            fp, fn = _fpir_fnir(t, sp)
            rows.append(dict(dataset=split, split=i+1, method=method, threshold=t,
                             changed_decisions=changed, eyes=len(ids), gallery=len(g), known=len(e), unknown=len(u),
                             false_accepts=int((su >= t).sum()), fpir_pct=100*fp,
                             fnir_pct=100*fn, abs_error_pp=100*abs(fp-TARGET)))
    df = pd.DataFrame(rows)
    ref = evaluate(scores, it, ok, n_strangers=n_unknown, n_splits=hc["n_splits"],
                   bootstrap=1, targets=(TARGET,), calibrate_gallery=True)["gallery_calibrated"]["fpir_0.01"]
    for metric in ("fpir", "fnir"):
        values = df.loc[df.method == "independence", metric + "_pct"].to_numpy() / 100
        np.testing.assert_allclose([values.mean(), values.std()],
                                   [ref[metric]["mean"], ref[metric]["std"]], atol=0.000051)
    return df


if __name__ == "__main__":
    config = load_config()
    data = pd.concat([compare(config, split) for split in ("val", "test")], ignore_index=True)
    # Cùng quy ước với harness: std tổng thể qua các split (ddof=0).
    summary = []
    for (dataset, method), group in data.groupby(["dataset", "method"]):
        row = dict(dataset=dataset, method=method, mae_pp=group.abs_error_pp.mean())
        for col in ("threshold", "fpir_pct", "fnir_pct"):
            a = group[col].to_numpy()
            for stat in ("mean", "std", "min", "max"):
                row[f"{col}_{stat}"] = getattr(np, stat)(a)
        summary.append(row)
    out = resolve("../report/analysis")
    out.mkdir(exist_ok=True)
    data.to_csv(out / "arciris_calibration_splits.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(out / "arciris_calibration_summary.csv", index=False)
    print(table.round(5).to_string(index=False))
