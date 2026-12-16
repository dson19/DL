"""Train embedder trên Thousand train. AdamW, LR head ArcFace = lr × head_lr_mult, warmup rồi cosine theo iteration,
AMP (ArcFace luôn fp32). best.pth = EER nhỏ nhất trên val (best_head.pth: head ArcFace cùng epoch); last.pth để train tiếp.
Distill (train.distill.teacher = thư mục run teacher): loss = ArcFace + weight · (1 − cos(embedding student, embedding teacher)),
teacher đóng băng, chạy trên đúng ảnh đã augment của student (cùng kiểu input cố định) → hai embedding cùng số chiều.
train.distill.projector = true: phần bám teacher đi qua một Linear chiếu student → không gian teacher (chỉ dùng lúc train,
khởi tạo bằng Procrustes trực giao giữa tâm lớp của student và của teacher), để student giữ không gian embedding của nó."""

import math
import time

import pandas as pd
import torch
import torch.nn as nn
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


def procrustes_projector(model, teacher, cfg, stems, labels, n_classes, device):
    """Linear (không bias) chiếu student → teacher, khởi tạo bằng ma trận trực giao W = argmin ||S W − T|| (S, T: tâm lớp)."""
    S = class_means(model, cfg, stems, labels, n_classes, device)
    T = class_means(teacher, cfg, stems, labels, n_classes, device)
    U, _, Vh = torch.linalg.svd(S.T @ T)
    proj = nn.Linear(S.shape[1], T.shape[1], bias=False)
    with torch.no_grad():
        proj.weight.copy_((U @ Vh).T)                           # Linear tính x @ weight.T = x @ W
    return proj.to(device)


def train_one_epoch(model, head, loader, opt, sched, scaler, device, amp, teacher=None, kd_weight=0.0, proj=None):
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
            e = proj(emb.float()) if proj is not None else emb.float()
            kd = (1 - F.cosine_similarity(e, t.float(), dim=1)).mean()
            loss = loss + kd_weight * kd
            total_kd += kd.item()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        total_loss += loss.item()
    return total_loss / len(loader), total_kd / len(loader)


def fit(cfg, model, head, loader, val_set, opt, sched, scaler, device, run_dir, start=0, best=float("inf"), best_ep=0, log=None,
        teacher=None, proj=None):
    tc = cfg["embedder"]["train"]
    kd_weight = tc.get("distill", {}).get("weight", 0.0)
    log = log or []
    for ep in range(start + 1, tc["epochs"] + 1):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        loss, kd = train_one_epoch(model, head, loader, opt, sched, scaler, device, tc["amp"], teacher, kd_weight, proj)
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
                torch.save(head.state_dict(), run_dir / "best_head.pth")     # head cùng epoch → distill / train tiếp dùng W đã học
                msg += "  *"
        log.append(row)
        pd.DataFrame(log).to_csv(run_dir / "log.csv", index=False)
        torch.save({"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best": best, "best_ep": best_ep,
                    "proj": proj.state_dict() if proj is not None else None}, run_dir / "last.pth")
        print(msg, flush=True)
    return best, best_ep


def train(cfg, run_dir, device, resume=None, resume_lr=None):
    """resume: last.pth của run trước. Cosine cũ đã về ~0 nên đặt lại lr (mặc định lr × 0.1), cosine mới cho phần còn lại, không warmup."""
    ec, tc = cfg["embedder"], cfg["embedder"]["train"]
    stems, labels, n_classes = train_items(cfg)
    model = build_model(ec, pretrained=ec["pretrained"] and resume is None).to(device)
    init = None
    if tc.get("init_from") and resume is None:                  # khởi tạo từ một run đã train (cùng kiến trúc), vd student distill
        init = torch.load(resolve(tc["init_from"]), map_location=device, weights_only=True)
        if "model" in init:                                     # last.pth: {"model", "head", ...} → model + head cùng epoch
            model.load_state_dict(init["model"])
            print(f"khởi tạo từ {tc['init_from']} (epoch {init['epoch']})", flush=True)
        else:                                                   # best.pth: chỉ state_dict của model
            model.load_state_dict(init)
            print(f"khởi tạo từ {tc['init_from']}", flush=True)
    head = Arcface(n_classes, ec["embed_dim"], ec["arcface"]["scale"], ec["arcface"]["margin"]).to(device)
    if tc["head_init"] == "init_from" and resume is None:       # head ArcFace đã học, cùng epoch với model của init_from
        src = resolve(tc["init_from"])
        head.load_state_dict(init["head"] if "head" in init
                             else torch.load(src.with_name(src.stem + "_head.pth"), map_location=device, weights_only=True))
        print("head ArcFace nạp từ checkpoint (không dựng lại)", flush=True)
    teacher = load_teacher(tc["distill"], device) if tc.get("distill", {}).get("teacher") else None
    if tc["head_init"] in ("class_mean", "teacher_class_mean") and resume is None:
        src = teacher if tc["head_init"] == "teacher_class_mean" else model   # teacher: tâm lớp trong không gian teacher
        with torch.no_grad():
            head.W.copy_(class_means(src, cfg, stems, labels, n_classes, device).to(device))
    proj = None
    if teacher is not None and tc["distill"].get("projector"):
        proj = (procrustes_projector(model, teacher, cfg, stems, labels, n_classes, device) if resume is None
                else nn.Linear(ec["embed_dim"], ec["embed_dim"], bias=False).to(device))   # resume: trọng số nạp từ last.pth
    groups = [{"params": model.parameters(), "lr": tc["lr"]},
              {"params": head.parameters(), "lr": tc["lr"] * tc["head_lr_mult"]}]
    if proj is not None:                                         # projector học cùng lr với head
        groups.append({"params": proj.parameters(), "lr": tc["lr"] * tc["head_lr_mult"]})
    opt = torch.optim.AdamW(groups, weight_decay=tc["weight_decay"])
    scaler = torch.amp.GradScaler(enabled=tc["amp"])
    loader = make_loader(cfg, stems, labels)
    val_set = load_set(cfg, "val")
    if teacher is not None:
        print(f"distill từ {tc['distill']['teacher']} (weight {tc['distill']['weight']}"
              + (", có projector" if proj is not None else "") + ")", flush=True)
    print(f"train {len(stems)} ảnh, {n_classes} lớp | val {len(val_set['stems'])} ảnh | {ec['backbone']} OS{ec['output_stride']}, "
          f"{ec['in_channels']} kênh", flush=True)
    if resume is None:
        sched = make_sched(opt, tc["epochs"] * len(loader), tc["warmup_epochs"] * len(loader))
        return fit(cfg, model, head, loader, val_set, opt, sched, scaler, device, run_dir, teacher=teacher, proj=proj)
    ck = torch.load(resume, map_location=device, weights_only=True)
    model.load_state_dict(ck["model"])
    head.load_state_dict(ck["head"])
    if proj is not None:
        proj.load_state_dict(ck["proj"])
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    lr = resume_lr or tc["lr"] * 0.1
    for g, x in zip(opt.param_groups, (lr, lr * tc["head_lr_mult"], lr * tc["head_lr_mult"])):
        g["lr"] = g["initial_lr"] = x
    sched = make_sched(opt, (tc["epochs"] - ck["epoch"]) * len(loader), 0)
    log = pd.read_csv(run_dir / "log.csv").to_dict("records")
    return fit(cfg, model, head, loader, val_set, opt, sched, scaler, device, run_dir, ck["epoch"], ck["best"], ck["best_ep"], log,
               teacher, proj)
