"""Đánh giá embedder qua harness (iris/eval/harness.py): Thousand val / test, Interval (chéo camera) toàn bộ + 49 người v1.
Ba cách chấm: embedder (cosine), IrisCode (1 − Hamming chuẩn hoá Daugman), fusion (tổng có trọng số của điểm chuẩn hoá z).
Mọi thứ ước lượng trên Thousand VAL rồi giữ nguyên khi chấm tập khác: ngưỡng, số bit tham chiếu IrisCode, thống kê z."""

import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from iris.classic import iriscode as ic
from iris.config import resolve
from iris.embedder.dataset import EmbedDataset, load_report
from iris.eval.harness import choose_thresholds, evaluate, gallery_impostor_stats, verification
from iris.eval.protocol import eval_items, load_metadata, n_enrolled_ids, stem

SETS = {  # tên → (dataset, split, chỉ 49 người v1, khoá số người lạ trong cfg["harness"]["strangers"])
    "val": ("thousand", "val", False, "thousand_val"),
    "thousand_test": ("thousand", "test", False, "thousand_test"),
    "interval": ("interval", "test", False, "interval"),
    "interval_v1": ("interval", "test", True, "interval_v1"),
}


def load_set(cfg, name):
    ds, sp, v1, key = SETS[name]
    items = eval_items(load_metadata(cfg), ds, sp, v1, cfg["split"]["gallery_per_eye"][ds])
    stems = items.path.map(stem).tolist()
    ok = load_report(cfg).ok.reindex(stems).to_numpy().astype(bool)
    return {"items": items, "stems": stems, "ok": ok, "n_strangers": cfg["harness"]["strangers"][key]}


@torch.inference_mode()
def embed(model, cfg, stems, device, shifts=(0,)):
    """→ mảng (n_shift, N, D). Ảnh lỗi QC vẫn có embedding, harness bỏ qua qua `ok`."""
    tc = cfg["embedder"]["train"]
    model.eval()
    out = []
    for k in shifts:
        dl = DataLoader(EmbedDataset(cfg, stems, shift=k), tc["batch_size"], num_workers=tc["num_workers"])
        out.append(torch.cat([model(x.to(device)).float().cpu() for x in dl]).numpy())
    return np.stack(out)


def similarity(E, items, shifts=(0,), reduce="max"):
    """E (n_shift, N, D) → S (N×N), chỉ điền cột gallery (đủ cho harness)."""
    gal = np.flatnonzero((items["role"] == "gallery").to_numpy())
    E0 = E[list(shifts).index(0)]                                     # gallery: không dịch
    sims = np.einsum("knd,gd->kng", E, E0[gal])
    S = np.full((E.shape[1], E.shape[1]), np.nan)
    S[:, gal] = sims.max(0) if reduce == "max" else sims.mean(0)
    return S


def score(model, cfg, s, device):
    sh = cfg["eval"]["shifts"]
    return similarity(embed(model, cfg, s["stems"], device, sh), s["items"], sh, cfg["eval"]["shift_reduce"])


def rank1_fast(S, items, ok):
    """Rank-1 đóng, không chia người lạ, để theo dõi lúc train. Ảnh probe trượt QC tính là sai."""
    role, cls = items["role"].to_numpy(), items["cls"].to_numpy().astype(str)
    gal = np.flatnonzero((role == "gallery") & ok)
    probes = np.flatnonzero(role == "probe")
    pred = cls[gal[S[np.ix_(probes, gal)].argmax(1)]]
    return float(((pred == cls[probes]) & ok[probes]).mean())


def val_metrics(model, cfg, s, device):
    """Theo dõi lúc train. FNIR@FPIR 1%: trung bình qua các lần chia người lạ, không bootstrap cho nhanh."""
    S = score(model, cfg, s, device)
    op = evaluate(S, s["items"], s["ok"], n_strangers=s["n_strangers"], n_splits=cfg["harness"]["n_splits"],
                  bootstrap=1, targets=(0.01,))["open_set"]["operating_points"]["fpir_0.01"]
    return {"eer": verification(S, s["items"], s["ok"])["eer"], "rank1": rank1_fast(S, s["items"], s["ok"]),
            "fnir": op["fnir"]["mean"]}


METHODS = ("embedder", "iriscode", "fusion")


def iriscode_score(cfg, s, n_ref=None):
    """S (N×N, chỉ cột gallery) = 1 − HD chuẩn hoá Daugman, dịch vòng. n_ref: số bit tham chiếu (lấy từ val). → (S, n_ref)"""
    c = cfg["iriscode"]
    proc = resolve(cfg["data"]["processed_dir"])
    tpl = ic.templates_from_npz([proc / f"{st}.npz" for st in s["stems"]], c["wavelength"], c["specular"], c["sigma_on_f"], c["width"])
    gal = np.flatnonzero((s["items"].role == "gallery").to_numpy())
    S, _, n_ref = ic.gallery_similarity(tpl, gal, c["shifts"], n_ref)
    return S, n_ref


def impostor_stats(S, s):
    """Trung bình, độ lệch chuẩn của điểm impostor (ảnh × ảnh gallery của người khác) — để chuẩn hoá z."""
    items, ok = s["items"], s["ok"]
    gal = np.flatnonzero((items.role == "gallery").to_numpy())
    person = items.subject.to_numpy()
    imp = S[:, gal][(person[:, None] != person[gal][None]) & ok[:, None] & ok[gal][None]]
    return float(imp.mean()), float(imp.std())


def fuse(S_emb, S_ic, stats, weight):
    """w · z(embedder) + (1 − w) · z(IrisCode). NaN (cột không phải gallery) giữ nguyên NaN."""
    z = lambda S, k: (S - stats[k][0]) / stats[k][1]
    return weight * z(S_emb, "embedder") + (1 - weight) * z(S_ic, "iriscode")


def all_scores(cfg, model, s, device, methods, cal=None):
    """→ ({cách: S}, cal). cal = thông số lấy từ val (n_ref, thống kê z); None nghĩa là s CHÍNH LÀ val → tính mới."""
    S = {"embedder": score(model, cfg, s, device)}
    cal = dict(cal or {})
    if {"iriscode", "fusion"} & set(methods):
        S["iriscode"], cal["n_ref"] = iriscode_score(cfg, s, cal.get("n_ref"))
    if "fusion" in methods:
        if "stats" not in cal:
            cal["stats"] = {k: impostor_stats(S[k], s) for k in ("embedder", "iriscode")}
        S["fusion"] = fuse(S["embedder"], S["iriscode"], cal["stats"], cfg["fusion"]["weight"])
    return S, cal                                           # đủ mọi điểm đã tính (fusion cần cả embedder lẫn IrisCode)


def gallery_calibrated(cfg, S, s, methods, kw):
    """Hiệu chỉnh trên chính gallery của tập (khi đổi camera / dataset, không dùng gì của val):
    ngưỡng = harness calibrate_gallery (mỗi lần chia chỉ dùng gallery người đăng ký); fusion: thống kê z cũng từ gallery.
    Gần đúng: thống kê z tính một lần trên gallery của cả tập (gồm cả người sẽ làm người lạ ở lần chia đó)."""
    out = {}
    for m in methods:
        Sm = S[m]
        if m == "fusion":
            st = {k: gallery_impostor_stats(S[k], s["items"], s["ok"]) for k in ("embedder", "iriscode")}
            Sm = fuse(S["embedder"], S["iriscode"], st, cfg["fusion"]["weight"])
        out[m] = evaluate(Sm, s["items"], s["ok"], n_strangers=s["n_strangers"], n_splits=kw["n_splits"], bootstrap=1,
                          targets=kw["targets"], calibrate_gallery=True)["gallery_calibrated"]
    return out


def run_eval(cfg, model, names, device, methods=("embedder",)):
    """→ ({cách: {tên tập: report}}, cal). 'val' luôn tính trước: ngưỡng, n_ref, thống kê z cho các tập khác."""
    hc = cfg["harness"]
    kw = dict(n_splits=hc["n_splits"], bootstrap=hc["bootstrap"], targets=tuple(hc["fpir_targets"]))
    far = tuple(cfg["eval"]["far_targets"])
    v = load_set(cfg, "val")
    Sv, cal = all_scores(cfg, model, v, device, methods)
    rep = {m: {} for m in methods}
    for m in methods:
        rep[m]["val"] = evaluate(Sv[m], v["items"], v["ok"], n_strangers=v["n_strangers"], **kw)
        rep[m]["val"]["verification"] = verification(Sv[m], v["items"], v["ok"], far)
    for m, g in gallery_calibrated(cfg, Sv, v, methods, kw).items():
        rep[m]["val"]["gallery_calibrated"] = g
    for n in names:
        if n == "val":
            continue
        s = load_set(cfg, n)
        S, _ = all_scores(cfg, model, s, device, methods, cal)
        for m in methods:
            thr = choose_thresholds(Sv[m], v["items"], v["ok"], n_ids=n_enrolled_ids(s["items"], s["n_strangers"]), targets=kw["targets"])
            rep[m][n] = evaluate(S[m], s["items"], s["ok"], n_strangers=s["n_strangers"], fixed_thresholds=thr, **kw)
            rep[m][n]["verification"] = verification(S[m], s["items"], s["ok"], far)
        for m, g in gallery_calibrated(cfg, S, s, methods, kw).items():
            rep[m][n]["gallery_calibrated"] = g
    return rep, cal


def summary(rep):
    """Chỉ số chính của 1 report. fnir@fpir1%: ngưỡng chọn trên chính tập đó (như mọi số đã báo);
    nếu có ngưỡng từ val ('fixed') thì báo thêm FNIR và FPIR thật ở ngưỡng đó."""
    op, ver = rep["open_set"]["operating_points"], rep["verification"]
    out = {"fnir@fpir1%": op["fpir_0.01"]["fnir"]["mean"], "eer": ver["eer"], "rank1": rep["closed_set"]["rank1"],
           "tar@far0.1%": ver["tar@far0.001"], "tar@far0.01%": ver["tar@far0.0001"], "fte": rep["fte"]}
    if "fixed" in rep:
        fx = rep["fixed"]["fpir_0.01"]
        out |= {"fnir@fpir1% (ngưỡng val)": fx["fnir"]["mean"], "fpir thật (ngưỡng val)": fx["fpir"]["mean"]}
    if "gallery_calibrated" in rep:
        g = rep["gallery_calibrated"]["fpir_0.01"]
        out |= {"fnir@fpir1% (hiệu chỉnh gallery)": g["fnir"]["mean"], "fpir thật (hiệu chỉnh gallery)": g["fpir"]["mean"]}
    return out


@torch.inference_mode()
def measure_speed(model, cfg, device):
    """ms/ảnh của embedder, batch 1, median."""
    ec = cfg["embedder"]
    def run(dev, warm, n):
        m = model.to(dev).eval()
        x = torch.rand(1, ec["in_channels"], ec["height"], ec["width"], device=dev)
        ts = []
        for i in range(warm + n):
            if dev == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            m(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            if i >= warm:
                ts.append((time.perf_counter() - t) * 1e3)
        return float(np.median(ts))
    out = {"cpu_ms": run("cpu", 3, 30)}
    if device == "cuda":
        out["gpu_ms"] = run("cuda", 30, 200)
    return out
