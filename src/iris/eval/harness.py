"""Harness eval dùng chung cho mọi phương án — phương án chỉ cần đưa vào ma trận độ giống giữa các ảnh.

Đầu vào:
  S     : N×N, S[i, j] = độ giống giữa ảnh i (vai probe) và ảnh j (vai gallery); cao = giống.
          N = mọi ảnh của tập eval (gallery + probe), vì ảnh gallery của người lạ cũng là probe người lạ.
  items : DataFrame N dòng, cột cls (subject_eye), subject, role ∈ {gallery, probe}; cùng thứ tự với S.
  ok    : bool N — trích template được không. Ảnh hỏng: gallery → bỏ khỏi gallery (mắt hết ảnh gallery = FTE),
          probe → coi như bị từ chối (người đăng ký: tính vào FNIR; người lạ: không bị nhận nhầm).

(Port từ v1.1, giữ nguyên từ v2 cũ — đã kiểm chứng: đưa embedding v1 vào → ra đúng số của v1/outputs/eval_report.json
(scripts/check_harness_v1.py, xem lịch sử git). Ma trận S chỉ cần đúng ở các CỘT gallery; cột khác có thể là NaN.)

Báo cáo (cùng giao thức với v1/scripts/evaluate.py — với S = cosine của v1 cho ra đúng số của v1):
  closed_set : Rank-1/5/10 (toàn bộ người eval đều đăng ký) + KTC95 Rank-1, bootstrap theo người
  open_set   : chia 3:1 theo người N_SPLITS lần (mỗi lần n_strangers người lạ thật, không có ảnh trong gallery);
               ngưỡng chọn ngay trên tập này tại FPIR mục tiêu (lạc quan) → FNIR mean ± std + KTC95 bootstrap
               theo người; DET trung bình các lần chia
  fixed      : (nếu có fixed_thresholds — ngưỡng chọn trên val) FPIR/FNIR thật tại các ngưỡng đó
  gallery_calibrated : (nếu calibrate_gallery) ngưỡng chỉ từ gallery người đăng ký → FPIR/FNIR thật
  fte, fta   : tỉ lệ mắt không đăng ký được, tỉ lệ ảnh probe không trích được template
Chấp nhận khi điểm ≥ ngưỡng, ở mọi chỗ.
"""
import random

import numpy as np

CMC_RANKS = (1, 5, 10)
SEED, N_SPLITS, BOOTSTRAP, FPIR_TARGETS, THRESHOLD_GRID = 42, 10, 200, (0.05, 0.01), 400


def _ci95(v):
    return [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]


def _mean_std(v):
    return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}


def _groups(person):
    """Chỉ số các dòng của từng người — đơn vị lấy mẫu bootstrap là NGƯỜI."""
    return [np.flatnonzero(person == p) for p in np.unique(person)]


def _id_scores(S, rows, cols, gal_cls, ids):
    """Điểm theo danh tính = max qua các ảnh gallery của danh tính đó."""
    s = S[np.ix_(rows, cols)]
    return np.stack([s[:, gal_cls == c].max(axis=1) for c in ids], axis=1)


def _fpir_fnir(t, sp):
    return float((sp["stranger"] >= t).mean()), float(1 - ((sp["top"] >= t) & sp["correct"]).mean())


def _gallery_threshold(S, g, cls, person, ids_e, target):
    """Ngưỡng chỉ từ GALLERY người đăng ký (không cần nhãn thêm, không đụng người lạ): mỗi ảnh gallery so với các
    danh tính của NGƯỜI KHÁC → tỉ lệ nhận nhầm từng cặp (ảnh, danh tính) của chính camera này, rồi quy đổi theo
    cỡ gallery K: FAR* = 1 − (1 − FPIR)^(1/K)."""
    sc = _id_scores(S, g, g, cls[g], ids_e)
    id_person = np.array([c.split("_")[0] for c in ids_e])
    imp = sc[person[g][:, None] != id_person[None]]
    return float(np.quantile(imp, 1 - (1 - (1 - target) ** (1 / len(ids_e)))))


def evaluate(S, items, ok=None, *, n_strangers, seed=SEED, n_splits=N_SPLITS, bootstrap=BOOTSTRAP,
             targets=FPIR_TARGETS, fixed_thresholds=None, calibrate_gallery=False):
    S = np.asarray(S, dtype=np.float64)
    n = len(items)
    ok = np.ones(n, bool) if ok is None else np.asarray(ok, bool)
    cls = items["cls"].to_numpy().astype(str)
    person = items["subject"].to_numpy().astype(str)
    is_gal = (items["role"] == "gallery").to_numpy()
    is_probe = (items["role"] == "probe").to_numpy()
    gal = np.flatnonzero(is_gal & ok)
    probes = np.flatnonzero(is_probe)
    gal_cls = cls[gal]
    rng_np = np.random.default_rng(seed)

    all_cls = np.unique(cls)
    enrolled_cls = np.unique(gal_cls)
    fte = 1 - len(enrolled_cls) / len(all_cls)
    fta = float((~ok[probes]).mean())

    # --- Closed-set: mọi người eval đều đăng ký ---
    ids = enrolled_cls
    sc = _id_scores(S, probes, gal, gal_cls, ids)
    sc[~ok[probes]] = -np.inf
    has_id = np.isin(cls[probes], ids)
    true_col = np.searchsorted(ids, cls[probes]).clip(0, len(ids) - 1)
    true_score = np.where(has_id & ok[probes], sc[np.arange(len(probes)), true_col], -np.inf)
    ranks = np.where(np.isfinite(true_score), (sc > true_score[:, None]).sum(1) + 1, np.iinfo(np.int32).max)
    pg = _groups(person[probes])
    rank1_ci = _ci95([(ranks[np.concatenate([pg[i] for i in rng_np.integers(len(pg), size=len(pg))])] == 1).mean()
                      for _ in range(bootstrap * n_splits)])
    closed = {f"rank{k}": round(float((ranks <= k).mean()), 4) for k in CMC_RANKS}
    closed["rank1_ci95"] = rank1_ci

    # --- Open-set: chia 3:1 theo người ---
    def split(strangers):
        st = np.isin(person, strangers)
        g = np.flatnonzero(is_gal & ok & ~st)
        ids_e = np.unique(cls[g])
        e_rows = np.flatnonzero(is_probe & ~st)
        s_rows = np.concatenate([np.flatnonzero(is_probe & st), np.flatnonzero(is_gal & st)])
        se = _id_scores(S, e_rows, g, cls[g], ids_e)
        se[~ok[e_rows]] = -np.inf
        pred = ids_e[se.argmax(1)]
        ss = _id_scores(S, s_rows, g, cls[g], ids_e).max(1)
        ss[~ok[s_rows]] = -np.inf
        correct = (pred == cls[e_rows]) & ok[e_rows]
        cal = {t: _gallery_threshold(S, g, cls, person, ids_e, t) for t in targets} if calibrate_gallery else {}
        return {"cal": cal, "stranger": ss, "stranger_person": person[s_rows], "top": se.max(1), "correct": correct,
                "correct_person": (np.array([c.split("_")[0] for c in pred]) == person[e_rows]) & ok[e_rows],
                "enr_person": person[e_rows], "n_ids": len(ids_e), "n_gal": len(g)}

    def bootstrap_fnir(sp, target):
        eg, sg = _groups(sp["enr_person"]), _groups(sp["stranger_person"])
        out = []
        for _ in range(bootstrap):
            e = np.concatenate([eg[i] for i in rng_np.integers(len(eg), size=len(eg))])
            g = np.concatenate([sg[i] for i in rng_np.integers(len(sg), size=len(sg))])
            t = np.quantile(sp["stranger"][g], 1 - target)
            out.append(1 - ((sp["top"][e] >= t) & sp["correct"][e]).mean())
        return out

    persons = sorted(set(person))
    rng = random.Random(seed)
    splits, boot = [], {t: [] for t in targets}
    for _ in range(n_splits):
        order = persons.copy()
        rng.shuffle(order)
        sp = split(sorted(order[:n_strangers]))
        for t in targets:
            boot[t] += bootstrap_fnir(sp, t)
        splits.append(sp)

    finite = np.concatenate([np.r_[sp["stranger"], sp["top"]] for sp in splits])
    finite = finite[np.isfinite(finite)]
    grid = np.unique(np.quantile(finite, np.linspace(0, 1, THRESHOLD_GRID)))
    det = np.array([[_fpir_fnir(t, sp) for t in grid] for sp in splits])        # split × thr × (fpir, fnir)

    op = {}
    for t in targets:
        thr = [float(np.quantile(sp["stranger"], 1 - t)) for sp in splits]
        op[f"fpir_{t:g}"] = {
            "threshold": _mean_std(thr),
            "fnir": _mean_std([_fpir_fnir(x, sp)[1] for x, sp in zip(thr, splits)]),
            "fnir_per_person": _mean_std([1 - ((sp["top"] >= x) & sp["correct_person"]).mean()
                                          for x, sp in zip(thr, splits)]),
            "fnir_ci95": _ci95(boot[t]),
        }
    report = {
        "n_images": n, "n_probes": int(len(probes)), "n_persons": len(persons), "n_strangers": n_strangers,
        "fte": round(fte, 4), "fta": round(fta, 4),
        "closed_set": closed,
        "open_set": {"operating_points": op,
                     "det": {"threshold": grid.round(5).tolist(),
                             "fpir": det[:, :, 0].mean(0).round(5).tolist(),
                             "fnir": det[:, :, 1].mean(0).round(5).tolist()}},
    }
    if calibrate_gallery:
        report["gallery_calibrated"] = {
            f"fpir_{t:g}": {"threshold": _mean_std([sp["cal"][t] for sp in splits]),
                            "fpir": _mean_std([_fpir_fnir(sp["cal"][t], sp)[0] for sp in splits]),
                            "fnir": _mean_std([_fpir_fnir(sp["cal"][t], sp)[1] for sp in splits])} for t in targets}
    if fixed_thresholds:
        report["fixed"] = {f"fpir_{t:g}": {"threshold": round(float(x), 4),
                                            "fpir": _mean_std([_fpir_fnir(x, sp)[0] for sp in splits]),
                                            "fnir": _mean_std([_fpir_fnir(x, sp)[1] for sp in splits])}
                           for t, x in fixed_thresholds.items()}
    return report


def choose_thresholds(S, items, ok=None, n_ids=None, targets=FPIR_TARGETS):
    """Ngưỡng cho test, chọn trên val — có tính tới cỡ gallery lúc dùng.

    FPIR phụ thuộc số danh tính trong gallery (người lạ có K lần "thử trúng"). Val nhỏ hơn test, nên ước lượng
    tỉ lệ nhận nhầm cho TỪNG CẶP (ảnh người lạ, một danh tính của người khác) trên val — mọi người val lần lượt
    làm người lạ, ~13k cặp — rồi quy đổi: FPIR ≈ 1 − (1 − FAR)^K  →  FAR* = 1 − (1 − FPIR)^(1/K).
    n_ids: số danh tính (mắt) sẽ có trong gallery lúc dùng; None = số danh tính của chính tập này.
    """
    S = np.asarray(S, dtype=np.float64)
    ok = np.ones(len(items), bool) if ok is None else np.asarray(ok, bool)
    person = items["subject"].to_numpy().astype(str)
    cls = items["cls"].to_numpy().astype(str)
    gal = np.flatnonzero((items["role"] == "gallery").to_numpy() & ok)
    ids = np.unique(cls[gal])
    sc = _id_scores(S, np.arange(len(items)), gal, cls[gal], ids)          # ảnh × danh tính
    id_person = np.array([c.split("_")[0] for c in ids])
    impostor = sc[(person[:, None] != id_person[None]) & ok[:, None]]
    K = len(ids) if n_ids is None else n_ids
    return {t: round(float(np.quantile(impostor, 1 - (1 - (1 - t) ** (1 / K)))), 4) for t in targets}


def _pairs(S, items, ok=None):
    """Điểm các cặp (ảnh i, ảnh gallery j), i ≠ j: cùng mắt (genuine) và khác người (impostor)."""
    S = np.asarray(S, dtype=np.float64)
    ok = np.ones(len(items), bool) if ok is None else np.asarray(ok, bool)
    cls = items["cls"].to_numpy().astype(str)
    person = items["subject"].to_numpy().astype(str)
    gal = np.flatnonzero((items["role"] == "gallery").to_numpy())
    X = S[:, gal]
    v = ok[:, None] & ok[gal][None] & (np.arange(len(items))[:, None] != gal[None])
    return X[v & (cls[:, None] == cls[gal][None])], X[v & (person[:, None] != person[gal][None])]


def gallery_impostor_stats(S, items, ok=None):
    """μ, σ của điểm giữa ảnh gallery của các NGƯỜI KHÁC NHAU — chuẩn hoá z cho fusion, theo từng camera."""
    S = np.asarray(S, dtype=np.float64)
    ok = np.ones(len(items), bool) if ok is None else np.asarray(ok, bool)
    person = items["subject"].to_numpy().astype(str)
    gal = np.flatnonzero((items["role"] == "gallery").to_numpy() & ok)
    X = S[np.ix_(gal, gal)][person[gal][:, None] != person[gal][None]]
    return float(X.mean()), float(X.std())


def verification(S, items, ok=None, far_targets=(1e-3, 1e-4)):
    """Xác thực 1:1 trên cặp (ảnh, ảnh gallery): EER và TAR@FAR (để so với các bài báo)."""
    gen, imp = _pairs(S, items, ok)
    t = np.unique(np.quantile(np.r_[gen, imp], np.linspace(0, 1, 4000)))
    far = np.array([(imp >= x).mean() for x in t])
    frr = np.array([(gen < x).mean() for x in t])
    k = int(np.argmin(np.abs(far - frr)))
    out = {"eer": round(float((far[k] + frr[k]) / 2), 5), "n_genuine": int(len(gen)), "n_impostor": int(len(imp))}
    for f in far_targets:
        thr = np.quantile(imp, 1 - f)
        out[f"tar@far{f:g}"] = round(float((gen >= thr).mean()), 4)
    return out
