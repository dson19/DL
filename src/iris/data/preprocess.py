import cv2
from iris.config import resolve


def read_gray(path):
    p = resolve(path)
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"There's no img at {path}")
    return img


def clahe(img, cfg):
    pc = cfg["preprocess"]
    tile = pc["clahe_tile"]
    return cv2.createCLAHE(clipLimit=pc["clahe_clip"], tileGridSize=(tile, tile)).apply(img)


def preprocess(path, cfg):
    return clahe(read_gray(path), cfg)
