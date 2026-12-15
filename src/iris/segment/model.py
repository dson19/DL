import numpy as np
import segmentation_models_pytorch as smp
import torch

from iris.config import resolve

BACKGROUND, IRIS, PUPIL = 0, 1, 2
NORM_MEAN, NORM_STD = 0.5, 0.5


def build_model(model_cfg, encoder_weights=None):
    return smp.create_model(
        arch=model_cfg["arch"],
        encoder_name=model_cfg["encoder_name"],
        encoder_weights=encoder_weights,
        in_channels=model_cfg["in_channels"],
        classes=model_cfg["num_classes"],
    )


def load_model(model_cfg, device):
    model = build_model(model_cfg).to(device)
    model.load_state_dict(torch.load(resolve(model_cfg["checkpoint"]), map_location=device, weights_only=True))
    return model.eval()


def img_to_tensor(img, device):
    x = (img.astype(np.float32) / 255 - NORM_MEAN) / NORM_STD
    return torch.from_numpy(x)[None, None].to(device)


@torch.inference_mode()
def predict(model, img, model_cfg):
    softmax_cls = model_cfg.get("softmax_classes", model_cfg["num_classes"])
    device = next(model.parameters()).device
    h, w = img.shape
    img = np.pad(img, ((0, -h % 32), (0, -w % 32)), mode="reflect")  # smp cần H, W chia hết cho 32 (Interval 280×320)
    x = img_to_tensor(img, device)
    output = model(x)
    cls = output[:, :softmax_cls].softmax(dim=1)
    return cls[0, :, :h, :w].cpu().numpy()
