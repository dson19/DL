"""Train embedder trên Thousand train. AdamW, LR head ArcFace = lr × head_lr_mult, warmup rồi cosine theo iteration,
AMP (ArcFace luôn fp32). best.pth = EER nhỏ nhất trên val; last.pth để train tiếp.
Distill (train.distill.teacher = thư mục run teacher): loss = ArcFace + weight · (1 − cos(embedding student, embedding teacher)),
teacher đóng băng, chạy trên đúng ảnh đã augment của student (cùng kiểu input cố định) → hai embedding cùng số chiều."""

import math
import time

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from iris.embedder.dataset import EmbedDataset, train_items
from iris.embedder.evaluate import load_set, val_metrics
from iris.config import load_config, resolve
from iris.embedder.model import Arcface, build_model, load_model


def make_sched(opt, total, warm):
    def f(it):
        return (it + 1) / warm if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(total - warm, 1)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def make_loader(cfg, stems, labels):
    tc = cfg["embedder"]["train"]
    return DataLoader(EmbedDataset(cfg, stems, labels, train=True), tc["batch_size"], shuffle=True, drop_last=True,
                      num_workers=tc["num_workers"], pin_memory=True, persistent_workers=True)


@torch.inference_mode()
def class_means(model, cfg, stems, labels, n_classes, device):
    """Embedding trung bình (chuẩn hoá L2) từng lớp trên ảnh train KHÔNG augment — khởi tạo head ArcFace khi fine-tune
    model đã pretrain cho mống mắt (ArcIris): logit đúng lớp cao ngay từ đầu, gradient không phá đặc trưng sẵn có."""
    model.eval()
    dl = DataLoader(EmbedDataset(cfg, stems), cfg["embedder"]["train"]["batch_size"], num_workers=cfg["embedder"]["train"]["num_workers"])
    E = torch.cat([model(x.to(device)).float().cpu() for x in dl])
    return F.normalize(torch.zeros(n_classes, E.shape[1]).index_add_(0, torch.tensor(labels), E), dim=1)


def load_teacher(dcfg, device):
    """Teacher đóng băng từ một run đã train (config.yaml + best.pth), vd models/arciris_ft."""
    tdir = resolve(dcfg["teacher"])
    teacher = load_model(load_config(tdir / "config.yaml")["embedder"], device, tdir / "best.pth")
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def train_one_epoch(model, head, loader, opt, sched, scaler, device, amp, teacher=None, kd_weight=0.0):
    model.train()
    head.train()
    total_loss = total_kd = 0
    for x, y in tqdm(loader, desc="train", leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(torch.device(device).type, enabled=amp):
            emb = model(x)
        loss = head(emb, y)                                     # ngoài autocast: ArcFace luôn fp32
        if teacher is not None:
            with torch.no_grad(), torch.autocast(torch.device(device).type, enabled=amp):
                t = teacher(x)
            kd = (1 - F.cosine_similarity(emb.float(), t.float(), dim=1)).mean()
            loss = loss + kd_weight * kd
            total_kd += kd.item()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        total_loss += loss.item()
    return total_loss / len(loader), total_kd / len(loader)


def fit(cfg, model, head, loader, val_set, opt, sched, scaler, device, run_dir, start=0, best=float("inf"), best_ep=0, log=None,
        teacher=None):
    tc = cfg["embedder"]["train"]
    kd_weight = tc.get("distill", {}).get("weight", 0.0)
    log = log or []
    for ep in range(start + 1, tc["epochs"] + 1):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        loss, kd = train_one_epoch(model, head, loader, opt, sched, scaler, device, tc["amp"], teacher, kd_weight)
        row = {"epoch": ep, "lr": lr, "loss": loss, "train_time": time.time() - t0}
        msg = f"ep {ep:2d}/{tc['epochs']}  lr {lr:.2e}  loss {loss:.3f}"
        if teacher is not None:
            row["kd"] = kd
            msg += f"  1−cos {kd:.3f}"
        msg += f"  {row['train_time']:.0f}s"
        if ep % tc["eval_every"] == 0 or ep == tc["epochs"]:
            m = val_metrics(model, cfg, val_set, device)
            row |= m
            msg += f"  val EER {m['eer'] * 100:.2f}%  Rank-1 {m['rank1'] * 100:.1f}%  FNIR@FPIR1% {m['fnir'] * 100:.1f}%"
            if m["eer"] < best:
                best, best_ep = m["eer"], ep
                torch.save(model.state_dict(), run_dir / "best.pth")
                msg += "  *"
        log.append(row)
        pd.DataFrame(log).to_csv(run_dir / "log.csv", index=False)
        torch.save({"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best": best, "best_ep": best_ep}, run_dir / "last.pth")
        print(msg, flush=True)
    return best, best_ep


def train(cfg, run_dir, device, resume=None, resume_lr=None):
    """resume: last.pth của run trước. Cosine cũ đã về ~0 nên đặt lại lr (mặc định lr × 0.1), cosine mới cho phần còn lại, không warmup."""
    ec, tc = cfg["embedder"], cfg["embedder"]["train"]
    stems, labels, n_classes = train_items(cfg)
    model = build_model(ec, pretrained=ec["pretrained"] and resume is None).to(device)
    if tc.get("init_from") and resume is None:                  # khởi tạo từ một run đã train (cùng kiến trúc), vd student distill
        model.load_state_dict(torch.load(resolve(tc["init_from"]), map_location=device, weights_only=True))
        print(f"khởi tạo từ {tc['init_from']}", flush=True)
    head = Arcface(n_classes, ec["embed_dim"], ec["arcface"]["scale"], ec["arcface"]["margin"]).to(device)
    teacher = load_teacher(tc["distill"], device) if tc.get("distill", {}).get("teacher") else None
    if tc["head_init"] in ("class_mean", "teacher_class_mean") and resume is None:
        src = teacher if tc["head_init"] == "teacher_class_mean" else model   # teacher: tâm lớp trong không gian teacher
        with torch.no_grad():
            head.W.copy_(class_means(src, cfg, stems, labels, n_classes, device).to(device))
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": tc["lr"]},
                             {"params": head.parameters(), "lr": tc["lr"] * tc["head_lr_mult"]}],
                            weight_decay=tc["weight_decay"])
    scaler = torch.amp.GradScaler(enabled=tc["amp"])
    loader = make_loader(cfg, stems, labels)
    val_set = load_set(cfg, "val")
    if teacher is not None:
        print(f"distill từ {tc['distill']['teacher']} (weight {tc['distill']['weight']})", flush=True)
    print(f"train {len(stems)} ảnh, {n_classes} lớp | val {len(val_set['stems'])} ảnh | {ec['backbone']} OS{ec['output_stride']}, "
          f"{ec['in_channels']} kênh", flush=True)
    if resume is None:
        sched = make_sched(opt, tc["epochs"] * len(loader), tc["warmup_epochs"] * len(loader))
        return fit(cfg, model, head, loader, val_set, opt, sched, scaler, device, run_dir, teacher=teacher)
    ck = torch.load(resume, map_location=device, weights_only=True)
    model.load_state_dict(ck["model"])
    head.load_state_dict(ck["head"])
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    lr = resume_lr or tc["lr"] * 0.1
    for g, x in zip(opt.param_groups, (lr, lr * tc["head_lr_mult"])):
        g["lr"] = g["initial_lr"] = x
    sched = make_sched(opt, (tc["epochs"] - ck["epoch"]) * len(loader), 0)
    log = pd.read_csv(run_dir / "log.csv").to_dict("records")
    return fit(cfg, model, head, loader, val_set, opt, sched, scaler, device, run_dir, ck["epoch"], ck["best"], ck["best_ep"], log,
               teacher)
