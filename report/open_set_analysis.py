"""Chạy từ gốc repo: python report/open_set_analysis.py (chỉ dùng điểm đã lưu)."""
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))
from iris.config import load_config, resolve
from iris.data.preprocess import clahe, read_gray
from iris.eval.harness import SEED, _gallery_threshold, _id_scores, _pairs
from iris.eval.protocol import eval_items, load_metadata, stem

MODELS = {"iriscode": "IrisCode", "mnv3_head": "MobileNetV3",
          "distill_head": "MobileNetV3 distill", "ft": "ArcIris fine-tune"}
TARGETS = np.arange(1, 101) / 1000


def analyse(cfg, it, ok, key):
    s = np.load(resolve(f"runs/embed_fixed/scores/thousand_test_{key}.npy"), mmap_mode="r")
    assert s.shape == (len(it), len(it))
    person, cls = it.subject.to_numpy(str), it.cls.to_numpy(str)
    gallery = it.role.to_numpy() == "gallery"
    rng = random.Random(SEED)
    points, errors = [], []
    for split in range(1, cfg["harness"]["n_splits"] + 1):
        order = sorted(set(person))
        rng.shuffle(order)
        unknown = np.isin(person, order[:cfg["harness"]["strangers"]["thousand_test"]])
        g = np.flatnonzero(gallery & ok & ~unknown)
        ids = np.unique(cls[g])
        e, u = np.flatnonzero(~gallery & ~unknown), np.flatnonzero(unknown)
        known = _id_scores(s, e, g, cls[g], ids)
        known[~ok[e]] = -np.inf
        correct = (ids[known.argmax(1)] == cls[e]) & ok[e]
        top = known.max(1)
        other = _id_scores(s, u, g, cls[g], ids)
        other[~ok[u]] = -np.inf
        best = other.max(1)
        # Mỗi split đặt lại ngưỡng theo phân vị như operating_points của harness.
        for target, t in zip(TARGETS, np.quantile(best, 1 - TARGETS)):
            points.append(dict(model=MODELS[key], split=split, target_pct=round(100*target, 1),
                               threshold=t, fpir_pct=100*(best >= t).mean(),
                               fnir_pct=100*(1 - (correct & (top >= t)).mean())))
        if key == "ft":
            t = _gallery_threshold(s, g, cls, person, ids, 0.01)
            for i in np.flatnonzero(best >= t):
                pred = ids[other[i].argmax()]
                candidates = g[cls[g] == pred]
                j = candidates[s[u[i], candidates].argmax()]
                errors.append(dict(split=split, probe=stem(it.path[u[i]]), subject=person[u[i]],
                                   eye=cls[u[i]], gallery=stem(it.path[j]), matched_eye=pred,
                                   score=best[i], threshold=t))
    if key == "ft":
        for j in (0, 1):
            i = np.flatnonzero(~gallery & ok)[0]
            k = np.flatnonzero(gallery & ok & ((cls == cls[i]) if j == 0 else (person != person[i])))[0]
            print(stem(it.path[i]), stem(it.path[k]), s[i, k])
    return points, errors


def plot_pairs(it, ok, out):
    """Verification 1:1. Mỗi nhóm có tổng tần suất 100%, giữ cả điểm ngoài [0, 1]."""
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.1), layout="constrained")
    rows = []
    for letter, ax, (key, name) in zip("abcd", axes.flat, MODELS.items()):
        scores = np.load(resolve(f"runs/embed_fixed/scores/thousand_test_{key}.npy"), mmap_mode="r")
        genuine, impostor = _pairs(scores, it, ok)
        iriscode = key == "iriscode"
        bins = np.linspace(.4, 1.1, 141) if iriscode else np.linspace(-.5, 1.02, 77)
        for label, a, color in (("Khác người", impostor, "#b35b16"),
                                ("Cùng mắt", genuine, "#00765c")):
            count, _ = np.histogram(a, bins)
            assert count.sum() == len(a)
            q05, median, q95 = np.quantile(a, [.05, .5, .95])
            rows.append(dict(model=name, group=label, pairs=len(a), p05=q05, median=median, p95=q95))
            ax.stairs(100 * count / len(a), bins, color=color, fill=True, alpha=.56, label=label)
            ax.axvline(median, ls="--", color=color, lw=1)
        ax.set_title(f"({letter}) {name}", fontsize=11, loc="left", weight="bold")
        ax.set_xlabel("1 − HD chuẩn hoá" if iriscode else "Cosine", fontsize=9)
        ax.set_xlim(bins[0], bins[-1])
        if not iriscode:
            ax.set_ylim(0, 11.5)
        ax.grid(axis="y", alpha=.2)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        if iriscode:
            ax.legend(frameon=False, fontsize=9)
    fig.supylabel("Tỉ lệ cặp trong từng nhóm (%)", fontsize=10)
    fig.savefig(ROOT / "figures/score_distributions.pdf")
    pd.DataFrame(rows).to_csv(out / "score_distributions.csv", index=False)
    plt.close(fig)


def plot_curves(points):
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    colors = ["#b35b16", "#7351a8", "#0073a8", "#00765c"]
    ax.axvline(1, ls=":", color="0.35", lw=1.2)
    for name, color, marker in zip(MODELS.values(), colors, "so^D"):
        m = points[points.model == name].groupby("target_pct")[["fpir_pct", "fnir_pct"]].mean()
        ax.plot(m.fpir_pct, m.fnir_pct, color=color, lw=1.8, label=name, marker=marker,
                markevery=[0, 2, 4, 9, 19, 49, 99], ms=5)
        print(name, m.loc[[.1, 1, 5, 10]].round(4))
    ax.set_xscale("log")
    ticks = [.1, .2, .5, 1, 2, 5, 10]
    ax.set_xticks(ticks, [str(x) for x in ticks])
    ax.set(xlabel="FPIR thực tế (%)", ylabel="FNIR (%)", ylim=(0, None))
    ax.grid(alpha=.22)
    ax.legend(frameon=False, ncol=2, fontsize=9)
    fig.savefig(ROOT / "figures/fnir_fpir.pdf")
    plt.close(fig)


def plot_errors(cfg, it, errors):
    paths = dict(zip(it.path.map(stem), it.path))
    cases = errors[errors.split == 7].sort_values("score", ascending=False)
    print(errors.nunique(), cases.nunique(), cases.subject.value_counts())
    selected = cases.drop_duplicates("subject").head(3)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.1), layout="constrained")
    for column, row in enumerate(selected.itertuples()):
        for i, (label, name) in enumerate([("Probe", row.probe), ("Gallery", row.gallery)]):
            ax = axes[i, column]
            ax.imshow(clahe(read_gray(paths[name]), cfg), cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{label}  {name}", fontsize=10, pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[1, column].set_xlabel(f"Cosine {row.score:.4f} ≥ {row.threshold:.4f}",
                                   color="#a33624", fontsize=10)
    fig.savefig(ROOT / "figures/unknown_accepts.pdf", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    cfg = load_config()
    it = eval_items(load_metadata(cfg), "thousand", "test", gallery_per_eye=cfg["split"]["gallery_per_eye"]["thousand"])
    qc = pd.read_csv(resolve(cfg["data"]["processed_dir"]) / "report.csv").set_index("stem")
    ok = qc.loc[it.path.map(stem), "ok"].to_numpy(bool)
    points, errors = [], []
    for key in MODELS:
        p, f = analyse(cfg, it, ok, key)
        points.extend(p)
        errors.extend(f)
    points, errors = pd.DataFrame(points), pd.DataFrame(errors)
    out = ROOT / "analysis"
    out.mkdir(exist_ok=True)
    points.to_csv(out / "fnir_fpir.csv", index=False)
    errors.to_csv(out / "unknown_accepts.csv", index=False)
    plot_pairs(it, ok, out)
    plot_curves(points)
    plot_errors(cfg, it, errors)
