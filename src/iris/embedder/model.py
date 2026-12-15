"""Embedder: backbone timm (features_only) → pool (gap | grid) → Linear + BN → vector chuẩn hoá L2; Arcface cho train.
ArcIris (backbone: arciris_iresnet100): iResNet-100 pretrain trên ảnh mống mắt NIR (CVRL), fine-tune trên Thousand."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from iris.config import resolve


def adapt_first_conv(net, in_channels, mask_init):
    # conv đầu từ 3 kênh RGB → kênh ảnh = trung bình RGB (như v2), các kênh sau (mask) khởi tạo riêng
    conv = next(m for m in net.modules() if isinstance(m, nn.Conv2d))
    w = conv.weight.data
    extra = torch.zeros_like(w[:, :in_channels - 1])
    if mask_init == "xavier":
        nn.init.xavier_uniform_(extra)
    conv.weight = nn.Parameter(torch.cat([w.mean(1, keepdim=True), extra], 1))
    conv.in_channels = in_channels


class Embedder(nn.Module):
    def __init__(self, embed_cfg, pretrained=False):
        super().__init__()
        self.pad = embed_cfg["circular_pad"]
        self.backbone = timm.create_model(
            embed_cfg["backbone"],
            pretrained=pretrained,
            in_chans=3 if pretrained else embed_cfg["in_channels"],   # pretrained: giữ đủ RGB rồi tự chuyển, không dùng cách của timm
            output_stride=embed_cfg["output_stride"],
            features_only=True,
        )
        if pretrained:
            adapt_first_conv(self.backbone, embed_cfg["in_channels"], embed_cfg["mask_init"])
        feat = self.backbone.feature_info.channels()[-1]
        self.pool = embed_cfg["pool"]
        if self.pool == "grid":    # giữ vị trí: cắt phần pad, Conv 1×1 giảm kênh từng ô rồi nối các ô
            cell = embed_cfg["output_stride"]
            self.crop = self.pad // cell                   # số ô ứng với phần circular pad mỗi bên (32 // 32 = 1)
            ch = embed_cfg["cell_channels"]
            self.reduce = nn.Conv2d(feat, ch, 1)
            feat = ch * (embed_cfg["height"] // cell) * (embed_cfg["width"] // cell)
        self.head = nn.Sequential(nn.Linear(feat, embed_cfg["embed_dim"]), nn.BatchNorm1d(embed_cfg["embed_dim"]))

    def forward(self, x):
        if self.pad > 0:
            x = F.pad(x, (self.pad, self.pad, 0, 0), mode="circular")
        x = self.backbone(x)[-1]                                # feature map sâu nhất
        if self.pool == "gap":
            x = x.mean((2, 3))
        else:
            if self.crop:
                x = x[..., self.crop:-self.crop]
            x = self.reduce(x).flatten(1)
        return F.normalize(self.head(x))


class ArcIris(nn.Module):
    """iResNet-100 của ArcIris: dải 1 kênh 64×512 → chép 3 kênh → 512 chiều → chuẩn hoá L2.
    Không circular pad, không pool riêng (fc + BN của iResNet là đầu ra). pretrained: nạp embedder.arciris_weights."""
    def __init__(self, embed_cfg, pretrained=False):
        super().__init__()
        from iris.embedder.arciris_net import iresnet100
        self.net = iresnet100()
        if pretrained:
            sd = torch.load(resolve(embed_cfg["arciris_weights"]), map_location="cpu", weights_only=True)
            self.net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)

    def forward(self, x):
        return F.normalize(self.net(x.expand(-1, 3, -1, -1)).float(), dim=1)


def build_model(embed_cfg, pretrained=False):
    if embed_cfg["backbone"] == "arciris_iresnet100":
        return ArcIris(embed_cfg, pretrained)
    return Embedder(embed_cfg, pretrained)


class Arcface(nn.Module):
    def __init__(self, n_classes, dim, s=64, m=0.5):
        super().__init__()
        self.W = nn.Parameter(torch.empty((n_classes, dim)))
        nn.init.xavier_uniform_(self.W)
        self.s, self.m = s, m

    def forward(self, emb, y):
        cos = F.linear(emb.float(), F.normalize(self.W.float())).clamp(-1 + 1e-7, 1 - 1e-7)
        th = torch.acos(cos)
        target = torch.where(th + self.m < math.pi, torch.cos(th + self.m), cos - self.m * math.sin(self.m))
        logits = torch.where(F.one_hot(y, cos.shape[1]).bool(), target, cos)
        return F.cross_entropy(logits * self.s, y)


def load_model(embed_cfg, device, checkpoint):
    embed_model = build_model(embed_cfg).to(device)
    embed_model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return embed_model.eval()
