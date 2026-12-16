"""Pipeline 1 ảnh, đầu-cuối: ảnh NIR → CLAHE → segment → fit + QC + rubber sheet → embedder (+ IrisCode nếu fusion) → 1:N.
fusion.weight = 1 (models/arciris_ft): điểm = cosine của embedder, IrisCode không dùng khi so khớp; < 1: fusion z với IrisCode.

Chỉ ghép lại các hàm của batch (scripts/normalize_all.py, iris/embedder/evaluate.py, iris/eval/harness.py) cho từng ảnh,
không viết lại logic: cùng CLAHE, cùng `normalize`, cùng `to_input`, cùng tham số IrisCode, cùng công thức fusion / ngưỡng.
Khác batch đúng một chỗ: thống kê z và ngưỡng tính từ gallery HIỆN CÓ (như `gallery_calibrated` của harness), nên tự cập nhật
khi đăng ký thêm / xoá người; số bit tham chiếu n_ref lấy từ val (eval.json của run) nếu có.

Dùng:
    sys = IrisSystem()                                 # nạp segment + embedder 1 lần
    sys.enroll("alice", [img1, img2, ...])             # img: mảng xám uint8 hoặc đường dẫn
    res = sys.identify(img)                            # res.accepted, res.identity, res.score, res.candidates
    sys.save("gallery.npz"); sys.load("gallery.npz")
"""

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from iris.classic import iriscode as ic
from iris.config import load_config, resolve
from iris.data.preprocess import clahe, read_gray
from iris.embedder.dataset import to_input
from iris.embedder.evaluate import fuse
from iris.embedder.model import load_model as load_embedder
from iris.eval.harness import _gallery_threshold, gallery_impostor_stats
from iris.localize import fit_circles
from iris.normalize import normalize
from iris.segment.model import load_model as load_segmenter
from iris.segment.model import predict

DEFAULT_RUN = "models/arciris_ft"            # config.yaml + eval.json trong repo, best.pth tải từ GitHub Release (scripts/download_weights.sh)
STAGE_KEYS = ("preprocess", "segmentation", "fit", "qc", "normalize", "split", "harness", "eval")   # base.yaml: như normalize_all + giao thức eval_embedder


# ---------------------------------------------------------------------------
# Kết quả
# ---------------------------------------------------------------------------
@dataclass
class Processed:
    """Kết quả bước ảnh → dải normalized. ok=False: `fail` là lý do QC trượt, không có dải."""
    ok: bool
    fail: str = ""
    pupil: np.ndarray | None = None          # (cx, cy, r) px ảnh gốc
    iris: np.ndarray | None = None
    img256: np.ndarray | None = None         # 64×256 (IrisCode)
    noise256: np.ndarray | None = None
    img512: np.ndarray | None = None         # 64×512 (embedder)
    noise512: np.ndarray | None = None
    valid: float = float("nan")              # tỉ lệ pixel dùng được của dải 512
    overlay: np.ndarray | None = None        # RGB, 2 đường tròn vẽ lên ảnh gốc
    metrics: dict = field(default_factory=dict)   # n_pupil, n_left, n_right, res_pupil, res_iris, ratio, offset, spill, valid
    ms: dict = field(default_factory=dict)        # thời gian từng bước (ms): clahe, segment, fit, normalize
    gray: np.ndarray | None = None           # ảnh gốc xám
    enh: np.ndarray | None = None            # sau CLAHE
    cls: np.ndarray | None = None            # mask 3 lớp (0 nền, 1 iris, 2 pupil)
    fit: dict | None = None                  # kết quả fit_circles (kèm điểm biên pupil / iris + cờ giữ lại)
    qc: list = field(default_factory=list)   # bảng QC: [{check, value, limit, status}]


@dataclass
class Template:
    emb: np.ndarray        # (D,) đã chuẩn hoá L2
    code: np.ndarray       # (64, 256, 2) bool
    mask: np.ndarray
    ms: dict = field(default_factory=dict)   # thời gian: embedder, iriscode


@dataclass
class EnrollResult:
    identity: str
    n_ok: int
    n_total: int
    failures: list         # [(chỉ số ảnh, lý do)]


@dataclass
class IdentifyResult:
    accepted: bool
    identity: str | None           # None nếu từ chối
    score: float                   # điểm fusion của ứng viên đầu (nan nếu không tính được)
    threshold: float
    candidates: list               # [(danh tính, điểm)] giảm dần, tối đa k
    reason: str = ""               # lý do từ chối khi không phải "điểm < ngưỡng"
    processed: Processed | None = None
    ms: dict = field(default_factory=dict)
    details: list = field(default_factory=list)      # mỗi ứng viên: cosine, HD, dịch, z, fusion (xem IrisSystem.scores)
    calibration: dict = field(default_factory=dict)  # ngưỡng, K, FPIR, FAR*, thống kê z, trọng số
    template: Template | None = None


# ---------------------------------------------------------------------------
# Hàm thuần (test được không cần model)
# ---------------------------------------------------------------------------
def person_of(identity):
    """Mã người của danh tính: 'S5001_L' → 'S5001' (hai mắt cùng người không phải impostor của nhau, như harness)."""
    return identity.split("_")[0]


def far_star(fpir, k):
    """FAR* mỗi cặp (ảnh, danh tính) để FPIR toàn gallery K danh tính ≈ fpir: 1 − (1 − FPIR)^(1/K)."""
    return 1 - (1 - fpir) ** (1 / k)


def top_k(scores, ids, k=5):
    """Điểm từng ảnh gallery + danh tính của ảnh đó → [(danh tính, điểm max)] giảm dần, k đầu."""
    best = {}
    for s, i in zip(scores, ids):
        best[i] = max(best.get(i, -np.inf), float(s))
    return sorted(best.items(), key=lambda t: -t[1])[:k]


def to_gray(img):
    """Ảnh vào (đường dẫn | mảng gray / RGB / BGR, uint8 hoặc float) → gray uint8 H×W."""
    if isinstance(img, (str, Path)):
        return read_gray(img)
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., 0] if a.shape[2] == 1 or (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all() \
            else cv2.cvtColor(a[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return np.ascontiguousarray(a if a.dtype == np.uint8 else np.clip(a, 0, 255).astype(np.uint8))


def qc_rows(m, fail, cfg):
    """Bảng QC: từng kiểm tra với giá trị, giới hạn (từ config) và trạng thái pass | fail | skipped (chưa tới bước đó).
    m: số liệu (n_pupil, n_left, n_right, res_pupil, ratio, offset, spill, valid); fail: lý do QC trượt ('' = đạt)."""
    fc, qc = cfg["fit"], cfg["qc"]
    seg = fail not in ("no_pupil", "no_iris")
    def row(name, val, limit, ok, fmt="{:.3f}"):
        if val is None:
            return {"check": name, "value": "—", "limit": limit, "status": "skipped"}
        return {"check": name, "value": fmt.format(val), "limit": limit, "status": "pass" if ok(val) else "fail"}
    g = m.get
    nlr = min(g("n_left", 1e9), g("n_right", 1e9)) if "n_left" in m else None
    return [
        {"check": "Có pupil và iris trong mask", "value": "có" if seg else fail, "limit": "—", "status": "pass" if seg else "fail"},
        row("Điểm biên pupil", g("n_pupil"), f"≥ {fc['min_points']}", lambda v: v >= fc["min_points"], "{:.0f}"),
        row("Điểm mỗi cung iris (min trái, phải)", nlr, f"≥ {fc['min_arc_points']}", lambda v: v >= fc["min_arc_points"], "{:.0f}"),
        row("Residual pupil (px)", g("res_pupil"), f"≤ {qc['max_residual_px']}", lambda v: v <= qc["max_residual_px"]),
        row("Tỉ lệ r_pupil / r_iris", g("ratio"), f"{qc['ratio_min']} … {qc['ratio_max']}", lambda v: qc["ratio_min"] <= v <= qc["ratio_max"]),
        row("Lệch tâm / r_iris", g("offset"), f"≤ {qc['max_center_offset']}", lambda v: v <= qc["max_center_offset"]),
        row("Spill (mask iris ngoài vòng)", g("spill"), f"≤ {qc['max_spill']}", lambda v: v <= qc["max_spill"]),
        row("Vùng iris dùng được", g("valid"), f"≥ {qc['min_valid_iris']}", lambda v: v >= qc["min_valid_iris"]),
    ]


def draw_overlay(gray, pupil, iris):
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for c, col in ((pupil, (0, 255, 0)), (iris, (255, 60, 60))):
        if c is not None:
            cv2.circle(out, (round(float(c[0]) * 16), round(float(c[1]) * 16)), round(float(c[2]) * 16), col, 1, cv2.LINE_AA, 4)
    return out


# ---------------------------------------------------------------------------
# Hệ thống
# ---------------------------------------------------------------------------
class IrisSystem:
    _pool = None                                 # cache eval_pool
    def __init__(self, run=DEFAULT_RUN, device=None, fpir=0.01):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fpir = fpir
        run_dir = resolve(run)
        base = load_config()
        cfg = load_config(run_dir / "config.yaml")                       # cấu hình embedder / iriscode / fusion của run (như eval_embedder.py)
        for k in STAGE_KEYS:                                             # tiền xử lý + fit giống normalize_all (base.yaml)
            cfg[k] = base[k]
        self.cfg = cfg
        self.seg = load_segmenter(cfg["segmentation"], self.device)
        self.emb_model = load_embedder(cfg["embedder"], self.device, run_dir / "best.pth")
        self.run_name = run_dir.name
        ev = run_dir / "eval.json"                                        # n_ref hiệu chỉnh trên val (cùng thang điểm với batch)
        self.n_ref = json.load(open(ev))["calibration"].get("n_ref") if ev.exists() else None
        self.clear()

    @property
    def fusion(self):
        """True: fusion z với IrisCode; False (fusion.weight = 1): điểm = cosine embedder, không tính cặp IrisCode."""
        return self.cfg.get("fusion", {}).get("weight", 0.5) < 1

    # ----- ảnh → dải -----
    def process(self, img) -> Processed:
        """CLAHE → segment → fit + QC → rubber sheet (đúng như scripts/normalize_all.py) + overlay + số liệu từng bước."""
        t = [time.perf_counter()]
        raw = to_gray(img)
        enh = clahe(raw, self.cfg)
        t.append(time.perf_counter())
        cls = predict(self.seg, enh, self.cfg["segmentation"]).argmax(0).astype(np.uint8)
        t.append(time.perf_counter())
        f = fit_circles(cls, self.cfg)
        t.append(time.perf_counter())
        r = normalize(raw, cls, self.cfg, fit=f)
        t.append(time.perf_counter())
        metrics = {k: float(f[k]) for k in ("n_pupil", "n_left", "n_right", "res_pupil", "res_iris", "ratio", "offset", "spill") if k in f}
        if "valid" in r:
            metrics["valid"] = float(r["valid"])
        fail = r["fail"] or ""
        p = Processed(ok=bool(r["ok"]), fail=fail, pupil=r.get("pupil"), iris=r.get("iris"), metrics=metrics,
                      overlay=draw_overlay(raw, r.get("pupil"), r.get("iris")), gray=raw, enh=enh, cls=cls, fit=f,
                      qc=qc_rows(metrics, fail, self.cfg),
                      ms=dict(zip(("clahe", "segment", "fit", "normalize"), (np.diff(t) * 1e3).tolist())))
        for k in ("img256", "noise256", "img512", "noise512"):
            setattr(p, k, r.get(k))
        p.valid = float(r.get("valid", np.nan))
        return p

    # ----- dải → template -----
    @torch.inference_mode()
    def embed(self, img512, noise512):
        ec = self.cfg["embedder"]
        x = to_input(img512, noise512, ec["in_channels"], ec["input_norm"], ec["mask_noise"])[None].to(self.device)
        return self.emb_model(x).float().cpu().numpy()[0]

    @torch.inference_mode()
    def embed_many(self, imgs, noises, bs=64):
        """Embedding cho nhiều dải (N, 64, 512) theo lô bs — nhanh hơn từng ảnh; lệch ~4e-4 / chiều so với batch 1 (cuDNN)."""
        ec = self.cfg["embedder"]
        inp = lambda i, n: to_input(i, n, ec["in_channels"], ec["input_norm"], ec["mask_noise"])
        out = [self.emb_model(torch.stack([inp(i, n) for i, n in zip(imgs[a:a + bs], noises[a:a + bs])]).to(self.device)).float().cpu().numpy()
               for a in range(0, len(imgs), bs)]
        return np.concatenate(out) if out else np.zeros((0, self.emb.shape[1]), np.float32)

    def encode(self, p: Processed) -> Template:
        if not p.ok:
            raise ValueError(f"ảnh trượt QC ({p.fail}), không có template")
        c = self.cfg["iriscode"]
        t0 = time.perf_counter()
        emb = self.embed(p.img512, p.noise512)
        t1 = time.perf_counter()
        code, mask = ic.encode_strip(p.img256, p.noise256, c["wavelength"], c["specular"], c["sigma_on_f"])
        return Template(emb, code, mask, {"embedder": (t1 - t0) * 1e3, "iriscode": (time.perf_counter() - t1) * 1e3})

    # ----- gallery -----
    def clear(self):
        self.ids, self.src = [], []
        self.emb = np.zeros((0, self.cfg["embedder"]["embed_dim"]), np.float32)
        self.code = np.zeros((0, 64, 256, 2), bool)
        self.mask = np.zeros((0, 64, 256, 2), bool)
        self._hd = self._nb = None          # HD / số bit so được từng cặp ảnh gallery (đúng cho n ảnh đầu), tính tăng dần
        self.source = ""
        self._cache = {}

    def identities(self):
        return sorted(set(self.ids))

    def enroll(self, identity, images, replace=False, sources=None, cache=False) -> EnrollResult:
        """Đăng ký `identity` bằng các ảnh (mảng / đường dẫn); ảnh trượt QC bị bỏ. Không ảnh nào đạt → không thêm gì."""
        return self.enroll_many({identity: list(images)}, replace=replace, cache=cache, sources={identity: sources} if sources else None)[0]

    def _from_cache(self, im):
        """Dải đã có trong processed_dir (kết quả normalize_all, khớp từng bit với process) cho ảnh dataset; None nếu không có."""
        if not isinstance(im, (str, Path)):
            return None
        f = resolve(self.cfg["data"]["processed_dir"]) / f"{Path(im).stem}.npz"
        if not f.exists():
            return None
        d = np.load(f)
        ok = bool(d["ok"])
        return {"ok": ok, "fail": str(d["fail"]), **({k: d[k] for k in ("img256", "noise256", "img512", "noise512")} if ok else {})}

    def enroll_many(self, groups, replace=False, cache=False, sources=None, progress=None) -> list:
        """Đăng ký nhiều danh tính {tên: [ảnh]} một lượt — embedding theo lô, IrisCode vector hoá.
        cache=True: ảnh là đường dẫn dataset có sẵn trong processed_dir thì lấy dải từ đó (không chạy segment / fit), còn lại chạy process.
        → [EnrollResult]; self.source ghi nguồn (số ảnh từ cache / chạy lại)."""
        groups = {str(k).strip(): list(v) for k, v in groups.items()}
        before = len(self.ids)
        for name in groups:
            if not name:
                raise ValueError("tên danh tính trống")
            if name in self.ids and not replace:
                raise ValueError(f"'{name}' đã đăng ký (replace=True để thay)")
        flat = [(name, i, im) for name, ims in groups.items() for i, im in enumerate(ims)]
        pg = lambda f, m: progress(f, m) if progress else None
        got = [None] * len(flat)
        if cache:
            got = []
            for n, t in enumerate(flat):                                   # tuần tự: luồng song song chậm hơn (GIL + zip)
                got.append(self._from_cache(t[2]))
                if n % 100 == 0:
                    pg(0.3 * n / len(flat), f"đọc cache {n}/{len(flat)}")
        n_cache = sum(g is not None for g in got)
        for n, (g, (name, i, im)) in enumerate(zip(got, flat)):
            if g is None:                                                  # chưa có trong cache → chạy cả pipeline
                p = self.process(im)
                got[n] = {"ok": p.ok, "fail": p.fail, **({k: getattr(p, k) for k in ("img256", "noise256", "img512", "noise512")} if p.ok else {})}
                pg(0.6 * (n + 1) / len(flat), f"chạy pipeline {n + 1}/{len(flat)}")
        good = [n for n, g in enumerate(got) if g["ok"]]
        emb = np.zeros((0, self.emb.shape[1]), np.float32)
        for a in range(0, len(good), 256):
            idx = good[a:a + 256]
            emb = np.concatenate([emb, self.embed_many([got[n]["img512"] for n in idx], [got[n]["noise512"] for n in idx])])
            pg(0.6 + 0.3 * min(a + 256, len(good)) / max(len(good), 1), f"embedding {min(a + 256, len(good))}/{len(good)}")
        c = self.cfg["iriscode"]
        code, mask = (ic.encode_strips([got[n]["img256"] for n in good], [got[n]["noise256"] for n in good], c["wavelength"], c["specular"], c["sigma_on_f"])
                      if good else (self.code[:0], self.mask[:0]))
        pg(1.0, "IrisCode xong")
        if replace:
            for name in groups:
                self.remove(name, missing_ok=True)
        row = {n: r for r, n in enumerate(good)}
        results = []
        for name, ims in groups.items():
            mine = [n for n, (nm, _, _) in enumerate(flat) if nm == name]
            ok = [n for n in mine if got[n]["ok"]]
            fails = [(flat[n][1], got[n]["fail"]) for n in mine if not got[n]["ok"]]
            if ok:
                r = [row[n] for n in ok]
                src = (sources or {}).get(name)
                self.ids += [name] * len(ok)
                self.src += [str(src[flat[n][1]]) if src else (str(flat[n][2]) if isinstance(flat[n][2], (str, Path)) else f"{name}#{flat[n][1]}") for n in ok]
                self.emb = np.concatenate([self.emb, emb[r]])
                self.code = np.concatenate([self.code, code[r]])
                self.mask = np.concatenate([self.mask, mask[r]])
            results.append(EnrollResult(name, len(ok), len(ims), fails))
        self._cache = {}
        note = f"{n_cache} ảnh lấy từ cache `processed/`, {len(flat) - n_cache} ảnh chạy lại pipeline"
        self.source = note if not self.source or not before else f"{self.source}; thêm: {note}"
        return results

    def remove(self, identity, missing_ok=False):
        keep = np.array([i != identity for i in self.ids], bool)
        if keep.all():
            if missing_ok:
                return
            raise KeyError(f"không có danh tính '{identity}'")
        self.ids = [i for i, k in zip(self.ids, keep) if k]
        self.src = [s for s, k in zip(self.src, keep) if k]
        self.emb, self.code, self.mask = self.emb[keep], self.code[keep], self.mask[keep]
        if self._hd is not None and self._hd.shape[0] == len(keep):        # ma trận cặp còn khớp gallery → chỉ cắt hàng / cột
            self._hd, self._nb = self._hd[np.ix_(keep, keep)], self._nb[np.ix_(keep, keep)]
        else:
            self._hd = self._nb = None
        self._cache = {}

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        pairs = {}
        if self.fusion:
            self._pairs()                                                   # lưu cả ma trận cặp → nạp xong không phải tính lại
            pairs = {"hd": self._hd, "nb": self._nb}
        np.savez(path, ids=np.array(self.ids, str), src=np.array(self.src, str), emb=self.emb,
                 code=self.code, mask=self.mask, run=self.run_name, shifts=self.cfg["iriscode"]["shifts"], **pairs)

    def load(self, path):
        d = np.load(path)
        if d["emb"].shape[1] != self.emb.shape[1] or d["code"].shape[1:] != self.code.shape[1:] \
                or ("run" in d.files and str(d["run"]) != self.run_name):     # cùng 512 chiều nhưng embedder khác → không dùng được
            raise ValueError("gallery không khớp embedder / IrisCode hiện tại")
        self.ids, self.src = d["ids"].tolist(), d["src"].tolist()
        self.emb, self.code, self.mask = d["emb"], d["code"], d["mask"]
        G = len(self.ids)
        have = "hd" in d.files and d["hd"].shape == (G, G) and int(d["shifts"]) == self.cfg["iriscode"]["shifts"]
        self._hd, self._nb = (d["hd"], d["nb"]) if have else (None, None)
        self.source = "nạp từ file đã lưu" + (" (ma trận điểm có sẵn, không tính lại)" if have else "")
        self._cache = {}
        return self

    # ----- hiệu chỉnh từ gallery -----
    def _packed(self):
        """Gallery IrisCode đã đóng gói (không dịch) — cache."""
        if "packed" not in self._cache:
            self._cache["packed"] = ic.pack_gallery(self.code, self.mask)
        return self._cache["packed"]

    def _pairs(self, progress=None):
        """HD / số bit so được của mọi cặp ảnh gallery (hàng dịch, cột không dịch) trên GPU; chỉ tính hàng / cột của ảnh mới thêm."""
        G, n0 = len(self.ids), 0 if self._hd is None else self._hd.shape[0]
        if n0 == G:
            return
        dev, sh = getattr(self, "device", None), self.cfg["iriscode"]["shifts"]
        sub = lambda lo, hi: (lambda f: progress(lo + (hi - lo) * f, f"IrisCode gallery × gallery {f:.0%}") if progress else None)
        hd, nb = np.ones((G, G)), np.zeros((G, G))
        hd[n0:], nb[n0:], _ = ic.hamming_matrix(self.code[n0:], self.mask[n0:], self.code, self.mask, sh, dev, progress=sub(0, 0.8 if n0 else 1))
        if n0:
            hd[:n0, n0:], nb[:n0, n0:], _ = ic.hamming_matrix(self.code[:n0], self.mask[:n0], self.code[n0:], self.mask[n0:], sh, dev, progress=sub(0.8, 1))
            hd[:n0, :n0], nb[:n0, :n0] = self._hd, self._nb
        self._hd, self._nb = hd, nb

    def calibrate(self, fpir=None, progress=None):
        """→ {'threshold', 'stats' (z), 'n_ref'} từ gallery hiện có; threshold=None nếu < 2 người (không có impostor để ước lượng)."""
        fpir = self.fpir if fpir is None else fpir
        key = ("cal", fpir)
        if key in self._cache:
            return self._cache[key]
        persons = np.array([person_of(i) for i in self.ids])
        cal = {"threshold": None, "stats": None, "n_ref": self.n_ref, "n_ids": len(self.identities()), "n_images": len(self.ids)}
        if len(set(persons)) >= 2:
            n_ref = self.n_ref
            gal = np.arange(len(self.ids))
            S = {"embedder": self.emb @ self.emb.T}
            if self.fusion:
                self._pairs(progress)
                n_ref = float(np.median(self._nb)) if self.n_ref is None else self.n_ref
                S["iriscode"] = ic.daugman_score(self._hd, self._nb, n_ref)
            items = pd.DataFrame({"subject": persons, "cls": self.ids, "role": "gallery"})
            stats = {k: gallery_impostor_stats(S[k], items) for k in S}
            F = fuse(S["embedder"], S["iriscode"], stats, self.cfg["fusion"]["weight"]) if self.fusion else S["embedder"]
            if progress:
                progress(1.0, "xong")
            cal.update(stats=stats, n_ref=n_ref, threshold=_gallery_threshold(F, gal, np.array(self.ids), persons, np.unique(self.ids), fpir))
        self._cache[key] = cal
        return cal

    # ----- 1:N -----
    def scores(self, t: Template, cal=None, detail=False):
        """Điểm (fusion, hoặc cosine nếu không fusion) của template với từng ảnh gallery → (G,). Cần cal['stats'] (gallery ≥ 2 người).
        detail=True: dict từng thành phần (G,): cos, [hd, nb, shift (cột), s_ic,] z_emb, [z_ic,] fused (= điểm dùng so ngưỡng)."""
        cal = cal or self.calibrate()
        s_emb = self.emb @ t.emb
        if not self.fusion:
            z = (s_emb - cal["stats"]["embedder"][0]) / cal["stats"]["embedder"][1]
            return {"cos": s_emb, "z_emb": z, "fused": s_emb} if detail else s_emb
        n = self.cfg["iriscode"]["shifts"]
        sc, sm = ic.pack_shifts(t.code, t.mask, n)
        gc, gm = self._packed()
        hd, nb, k = ic.hamming_row(sc, sm, gc, gm, return_shift=True)
        s_ic = ic.daugman_score(hd, nb, cal["n_ref"])
        fused = fuse(s_emb, s_ic, cal["stats"], self.cfg["fusion"]["weight"])
        if not detail:
            return fused
        z = lambda x, key: (x - cal["stats"][key][0]) / cal["stats"][key][1]
        return {"cos": s_emb, "hd": hd, "nb": nb, "shift": k - n, "s_ic": s_ic, "z_emb": z(s_emb, "embedder"), "z_ic": z(s_ic, "iriscode"),
                "fused": fused}

    def identify(self, img, k=5, fpir=None) -> IdentifyResult:
        """Ảnh → quyết định. Từ chối khi: gallery trống / < 2 người, ảnh trượt QC, hoặc điểm ứng viên đầu < ngưỡng."""
        t0 = time.perf_counter()
        nan = float("nan")
        p = self.process(img)
        if not p.ok:
            return IdentifyResult(False, None, nan, nan, [], f"QC trượt: {p.fail}", p, p.ms)
        if not self.ids:
            return IdentifyResult(False, None, nan, nan, [], "gallery trống", p, p.ms)
        cal = self.calibrate(fpir)
        if cal["threshold"] is None:
            return IdentifyResult(False, None, nan, nan, [], "gallery cần ≥ 2 người để hiệu chỉnh ngưỡng", p, p.ms)
        tpl = self.encode(p)
        t1 = time.perf_counter()
        d = self.scores(tpl, cal, detail=True)
        cand = top_k(d["fused"], self.ids, k)
        name, best = cand[0]
        acc = best >= cal["threshold"]
        details = []
        for n, (c, s) in enumerate(cand, 1):                    # ảnh gallery tốt nhất của mỗi ứng viên
            j = max((i for i, x in enumerate(self.ids) if x == c), key=lambda i: d["fused"][i])
            details.append({"rank": n, "identity": c, "src": self.src[j], **{key: float(v[j]) for key, v in d.items()}})
        K, fp = cal["n_ids"], self.fpir if fpir is None else fpir
        calib = {"threshold": cal["threshold"], "K": K, "fpir": fp, "far_star": far_star(fp, K), "stats": cal["stats"],
                 "n_ref": cal["n_ref"], "weight": self.cfg["fusion"]["weight"], "n_images": cal["n_images"]}
        ms = {**p.ms, **{f"encode_{a}": v for a, v in tpl.ms.items()}, "match": (time.perf_counter() - t1) * 1e3,
              "total": (time.perf_counter() - t0) * 1e3}
        return IdentifyResult(bool(acc), name if acc else None, best, cal["threshold"], cand, "", p, ms, details, calib, tpl)


# ---------------------------------------------------------------------------
# Nhãn thật + chọn ảnh thử (demo): ảnh test của Thousand + Interval, không bao giờ là ảnh đã nằm trong gallery
# ---------------------------------------------------------------------------
def eval_pool(system):
    """Mọi ảnh split test của Thousand trong metadata (repo DL chỉ dùng Thousand): path, stem, dataset, subject, eye, class_id.
    Cache trong system."""
    if system._pool is None:
        from iris.eval.protocol import load_metadata, stem as stem_
        d = load_metadata(system.cfg)
        d = d[(d.split == "test") & (d.dataset == "thousand")].sort_values("path").reset_index(drop=True)
        d["stem"] = d.path.map(stem_)
        system._pool = d
    return system._pool


def ground_truth(system, path):
    """Nhãn thật của ảnh test (tra theo tên file): subject, mắt, bộ, đã đăng ký hay người lạ, ảnh có nằm trong gallery không.
    None nếu không phải ảnh test (ảnh tự tải lên)."""
    if path is None or str(path) == "":
        return None
    d = eval_pool(system)
    r = d[d.stem == Path(str(path)).stem]
    if r.empty:
        return None
    r = r.iloc[0]
    gal = {Path(x).stem for x in system.src}
    return {"stem": r.stem, "path": r.path, "dataset": r.dataset, "subject": r.subject, "eye": r.eye, "cls": r.class_id,
            "enrolled": r.class_id in set(system.ids), "n_gallery": system.ids.count(r.class_id), "in_gallery": r.stem in gal}


def describe_truth(t):
    if t is None:
        return "Ảnh tự tải lên — không có nhãn thật."
    who = (f"đã đăng ký (danh tính {t['cls']}, {t['n_gallery']} ảnh trong gallery)" if t["enrolled"] else "người lạ (không có trong gallery)")
    return (f"**Nhãn thật:** {t['stem']} · {t['subject']} mắt {t['eye']} · {t['dataset'].capitalize()} test · {who}"
            + (" · ảnh này nằm trong gallery" if t["in_gallery"] else ""))


def random_probe(system, scope="any", dataset="any", rng=None):
    """Ảnh ngẫu nhiên từ split test. scope: any | enrolled (người đã đăng ký) | strangers; dataset: any | thousand | interval.
    Không bao giờ trả ảnh nằm trong gallery. None nếu không có ảnh phù hợp."""
    d = eval_pool(system)
    d = d[~d.stem.isin({Path(x).stem for x in system.src})]
    if dataset != "any":
        d = d[d.dataset == dataset]
    enr = d.class_id.isin(set(system.ids))
    d = d[enr] if scope == "enrolled" else d[~enr] if scope == "strangers" else d
    if d.empty:
        return None
    return d.path.iloc[(rng or random).randrange(len(d))]


def judge(truth, res: IdentifyResult):
    """So quyết định với nhãn thật → (mã, mô tả). Mã: correct_accept | misid | false_reject | correct_reject | false_accept | qc_fail | unknown."""
    qc = res.processed is not None and not res.processed.ok
    if truth is None:
        return "unknown", "ACCEPT" if res.accepted else "REJECT"
    if truth["enrolled"]:
        if qc:
            return "qc_fail", "Từ chối do QC trượt (FTE) — người này có trong gallery"
        if res.accepted:
            return ("correct_accept", f"Chấp nhận đúng: {res.identity}") if res.identity == truth["cls"] else \
                ("misid", f"Nhận nhầm: nhận là {res.identity}, thật là {truth['cls']}")
        return "false_reject", "Từ chối nhầm (false reject): người này có trong gallery"
    if qc:
        return "qc_fail", "Từ chối do QC trượt — người lạ nên từ chối là đúng, nhưng là lỗi chụp (FTE)"
    return ("false_accept", f"Chấp nhận nhầm (false accept): người lạ bị nhận là {res.identity}") if res.accepted else \
        ("correct_reject", "Từ chối đúng: người lạ bị từ chối")


# ---------------------------------------------------------------------------
# Gallery demo từ Thousand test (giao thức của README: gallery = 5 ảnh đầu mỗi mắt, còn lại = probe)
# + một ít người Interval (camera khác, gallery 2 ảnh / mắt) để thử chéo camera
# ---------------------------------------------------------------------------
DEMO_DIR = "demo"
DEMO_GALLERY = f"{DEMO_DIR}/gallery_thousand_test.npz"
DEMO_SAMPLES = "configs/demo_samples.yaml"      # ảnh mẫu bấm thử (chỉ ghi đường dẫn, không chép ảnh CASIA vào repo)


def build_demo_gallery(system: IrisSystem, n_subjects=30, seed=0, n_interval=0, progress=None, out=DEMO_GALLERY, use_cache=True):
    """Đăng ký n_subjects người ngẫu nhiên của Thousand TEST + n_interval người Interval (mỗi mắt 1 danh tính 'S5xxx_L');
    người Thousand còn lại là người lạ. → dict đường dẫn ảnh probe để thử. Lưu gallery vào `out` (None = không lưu)."""
    from iris.eval.protocol import eval_items, load_metadata
    meta, gp = load_metadata(system.cfg), system.cfg["split"]["gallery_per_eye"]
    sets = {}
    for ds in ("thousand", "interval"):
        it = eval_items(meta, ds, "test", False, gp[ds])
        subs = sorted(it.subject.unique())
        k = n_subjects if ds == "thousand" else n_interval
        enr = sorted(np.random.default_rng(seed).choice(subs, min(k, len(subs)), replace=False).tolist())
        sets[ds] = (it, subs, enr)
    system.clear()
    groups = {cls: d.path.tolist() for ds, (it, _, enr) in sets.items() for cls, d in it[it.subject.isin(enr) & (it.role == "gallery")].groupby("cls")}
    pg = lambda lo, hi: (lambda f, m="": progress(lo + (hi - lo) * f, m) if progress else None)
    system.enroll_many(groups, cache=use_cache, progress=pg(0, 0.45))          # dải từ cache processed/ (hoặc chạy lại), embedding theo lô
    system.calibrate(progress=pg(0.45, 0.95))                                   # HD gallery × gallery trên GPU, ngưỡng, z
    if out:
        system.save(resolve(out))
    if progress:
        progress(1.0, "xong")
    (it, subs, enr), (iv, _, ienr) = sets["thousand"], sets["interval"]
    probe, ivp = it[it.role == "probe"], iv[iv.role == "probe"]
    st = it[~it.subject.isin(enr) & (it.role == "gallery")]
    info = {"enrolled": enr, "strangers": [s for s in subs if s not in enr],
            "genuine": probe[probe.subject.isin(enr)].path.tolist(), "stranger_probes": probe[~probe.subject.isin(enr)].path.tolist(),
            "genuine_cls": probe[probe.subject.isin(enr)].cls.tolist(),
            "interval_genuine": ivp[ivp.subject.isin(ienr)].path.tolist(), "interval_genuine_cls": ivp[ivp.subject.isin(ienr)].cls.tolist(),
            "stranger_gallery": {c: d.path.tolist() for c, d in st.groupby("cls")}}
    if out:
        json.dump(info, open(resolve(out).with_suffix(".json"), "w"))
    return info


def load_demo_info(path=DEMO_GALLERY):
    f = resolve(path).with_suffix(".json")
    return json.load(open(f)) if f.exists() else None


def pick_demo_samples(system: IrisSystem, info, params, seed=0, out=DEMO_SAMPLES):
    """Chọn ảnh mẫu tự động từ metadata + report.csv và kiểm tra kết quả bằng chính pipeline (gallery demo đang nạp):
    đúng người (ACCEPT), người lạ (REJECT), ca lỗi đã biết (probe đúng người mà bị từ chối / nhận nhầm — README: phần lớn do kính),
    ảnh trượt QC, Interval (camera khác). params = {n_subjects, n_interval, seed} của gallery → lưu kèm để test dựng lại đúng gallery."""
    import yaml
    rng = random.Random(seed)
    out_l = []

    def pool(paths, ids=None):
        idx = list(range(len(paths)))
        rng.shuffle(idx)
        seen = set()
        for i in idx:
            key = ids[i] if ids else paths[i]
            if key not in seen:                                    # mỗi mắt tối đa 1 ảnh
                seen.add(key)
                yield paths[i], (ids[i] if ids else None)

    def add(case, label, path, expect, identity=None):
        out_l.append({"case": case, "label": label, "path": path, "expect": expect, **({"identity": identity} if identity else {})})

    def run(path):
        return system.identify(path)

    n = 0
    for path, cid in pool(info["genuine"], info["genuine_cls"]):
        r = run(path)
        if r.accepted and r.identity == cid:
            add("genuine", f"ACCEPT: đúng người {cid}", path, "accept", cid)
            n += 1
        if n == 4:
            break
    n = 0
    for path, _ in pool(info["stranger_probes"], [stem_of(p)[:5] + "_" + stem_of(p)[5] for p in info["stranger_probes"]]):
        if not run(path).accepted:
            add("stranger", "REJECT: người lạ (chưa đăng ký)", path, "reject")
            n += 1
        if n == 3:
            break
    n = 0
    for path, cid in pool(info["genuine"], info["genuine_cls"]):
        r = run(path)
        if not (r.accepted and r.identity == cid) and r.processed.ok:
            add("known_error", f"Lỗi đã biết: đúng người {cid} nhưng bị {'từ chối' if not r.accepted else 'nhận nhầm'} (thường do kính / mí che)",
                path, "reject" if not r.accepted else "wrong", cid)
            n += 1
        if n == 2:
            break
    rep = pd.read_csv(resolve(system.cfg["data"]["processed_dir"]) / "report.csv").fillna({"fail": ""})
    md = pd.read_csv(resolve(system.cfg["data"]["metadata"]))
    md["stem"] = md.path.map(stem_of)
    bad = md.merge(rep[~rep.ok.astype(bool)][["stem", "fail"]], on="stem")
    bad = bad[(bad.dataset == "thousand") & (bad.split == "test")].sort_values("path")
    for path in bad.path.tolist()[:50:7][:1]:                      # 1 ảnh, lấy cách quãng cho khỏi trùng người
        r = run(path)
        assert not r.processed.ok
        add("qc_fail", f"Trượt QC ({r.processed.fail}) → FTE", path, "fail")
    n = 0
    for path, cid in pool(info["interval_genuine"], info["interval_genuine_cls"]):
        r = run(path)
        if r.accepted and r.identity == cid:
            add("interval", f"ACCEPT: Interval (camera khác) {cid}", path, "accept", cid)
            n += 1
        if n == 2:
            break
    # ví dụ cho tab Enroll: 3 ảnh gallery của 1 mắt người lạ + đúng mắt đó có ảnh probe ở nhóm "stranger" nếu có
    cls = sorted(info["stranger_gallery"])[rng.randrange(len(info["stranger_gallery"]))]
    doc = {"gallery": dict(params), "samples": out_l, "enroll": {"name": cls, "images": info["stranger_gallery"][cls][:3]},
           "enroll_probe": [p for p in info["stranger_probes"] if stem_of(p)[:5] + "_" + stem_of(p)[5] == cls][:1]}
    if out:
        with open(resolve(out), "w") as f:
            yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True)
    return doc


def stem_of(p):
    return Path(p).stem


def load_demo_samples(path=DEMO_SAMPLES):
    import yaml
    f = resolve(path)
    return yaml.safe_load(open(f)) if f.exists() else None
