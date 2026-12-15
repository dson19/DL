"""Train model segment 3 lớp: CE + Dice, AdamW + cosine theo epoch, AMP; chọn best.pth theo score (IoU iris trừ phần pupil thiếu)."""

import time

import pandas as pd
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from iris.segment.dataset import SegDataset
from iris.segment.model import IRIS, PUPIL, build_model


def make_loss_fn(train_cfg):
    w_ce, w_dice = train_cfg["loss"]["ce"], train_cfg["loss"]["dice"]
    ce = torch.nn.CrossEntropyLoss()
    dice = smp.losses.DiceLoss("multiclass")
    def loss_fn(logits, y):
        return w_ce * ce(logits, y) + w_dice * dice(logits, y)
    return loss_fn


def train_one_epoch(model, loader, loss_fn, opt, scaler, device, amp):
    model.train()
    total_loss = 0
    for imgs, masks in tqdm(loader, desc="train", leave=False):
        imgs, masks = imgs.to(device), masks.to(device)
        with torch.autocast(torch.device(device).type, enabled=amp):
            logits = model(imgs)
            loss = loss_fn(logits, masks)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total_loss += loss.item()
    return {"train_loss": total_loss / len(loader)}


@torch.inference_mode()
def evaluate(model, loss_fn, loader, device):
    model.eval()
    total_loss = 0
    inter = {IRIS: 0, PUPIL: 0}
    union = {IRIS: 0, PUPIL: 0}
    for imgs, masks in tqdm(loader, desc="eval", leave=False):
        imgs, masks = imgs.to(device), masks.to(device)
        logits = model(imgs)
        loss = loss_fn(logits, masks)
        total_loss += loss.item()
        preds = logits.argmax(1)
        for c in (IRIS, PUPIL):
            p, t = preds == c, masks == c
            inter[c] += (p & t).sum().item()
            union[c] += (p | t).sum().item()
    iou_iris = inter[IRIS] / union[IRIS]
    iou_pupil = inter[PUPIL] / union[PUPIL]

    return {"val_loss": total_loss / len(loader), "iou_iris": iou_iris, "iou_pupil": iou_pupil,
            "miou": (iou_iris + iou_pupil) / 2}


@torch.inference_mode()
def per_image_iou(model, loader, device):
    """IoU riêng từng ảnh (evaluate cộng dồn cả tập → 1 số). Loader phải shuffle=False để khớp thứ tự stems."""
    model.eval()
    ious = {IRIS: [], PUPIL: []}
    for imgs, masks in tqdm(loader, desc="per-image", leave=False):
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs).argmax(1)
        for c in (IRIS, PUPIL):
            p, t = preds == c, masks == c
            inter = (p & t).sum((1, 2)).float()  # [B] — cộng theo H, W, giữ từng ảnh
            union = (p | t).sum((1, 2)).float()
            ious[c] += (inter / union).tolist()  # union = 0 (không có lớp c) → nan
    return pd.DataFrame({"stem": loader.dataset.stems, "iou_iris": ious[IRIS], "iou_pupil": ious[PUPIL]})


def seed_worker(worker_id):
    ds = torch.utils.data.get_worker_info().dataset
    if ds.aug is not None:
        ds.aug.set_random_seed(torch.initial_seed() % (2**32))


def make_loader(cfg, split, train):
    train_cfg = cfg["segmentation"]["train"]
    return DataLoader(
        SegDataset(cfg, split, train),
        batch_size= train_cfg["batch_size"],
        shuffle= train, drop_last=  train,
        num_workers= train_cfg["num_workers"],
        worker_init_fn= seed_worker,
        pin_memory= True
    )


def fit(train_cfg, model, train_loader, val_loader, loss_fn, opt, sched, scaler, device, run_dir):
    log = []
    best = float("-inf")
    best_ep = 0
    for ep in range(1, train_cfg["epochs"]+1):
        start_time = time.time()
        lr = opt.param_groups[0]["lr"]
        tr = train_one_epoch(model, train_loader, loss_fn, opt, scaler, device, train_cfg["amp"])
        va = evaluate(model, loss_fn, val_loader, device)
        sched.step()
        score = va["iou_iris"] - max(0, train_cfg["select_pupil_min"] - va["iou_pupil"])
        t = time.time() - start_time
        row = {"epoch": ep, "lr": lr, **tr, **va, "score": score, "time": t}
        log.append(row)
        pd.DataFrame(log).to_csv(run_dir/"log.csv", index=False)
        is_best = score > best
        if is_best:
            best = score
            best_ep = ep
            torch.save(model.state_dict(), run_dir/"best.pth")
        print(f"ep {ep:2d}/{train_cfg['epochs']}  lr {lr:.2e}  "
              f"train_loss {tr['train_loss']:.4f}  val_loss {va['val_loss']:.4f}  "
              f"iou_iris {va['iou_iris']:.4f}  iou_pupil {va['iou_pupil']:.4f}  "
              f"score {score:.4f}  {t:.0f}s{'  *' if is_best else ''}")
    return best, best_ep


def train(cfg, run_dir, device):
    train_cfg = cfg["segmentation"]["train"]
    model = build_model(cfg["segmentation"], cfg["segmentation"]["encoder_weights"]).to(device)
    loss_fn = make_loss_fn(train_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr = train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max= train_cfg["epochs"])
    scaler = torch.amp.GradScaler(enabled= train_cfg["amp"])
    train_loader = make_loader(cfg, "train", train= True)
    val_loader = make_loader(cfg, "val", train = False)
    return fit(train_cfg, model, train_loader, val_loader, loss_fn, opt, sched, scaler, device, run_dir)
