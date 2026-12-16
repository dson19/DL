#!/bin/bash
# Tải trọng số + metadata dùng cho demo / đánh giá từ Google Drive (không commit vào git vì > 100 MB):
#   models/seg/unetpp_mbv2.pth     UNet++ MobileNetV2 segmentation 3 lớp (27 MB)
#   models/arciris_ft/best.pth     ArcIris (iResNet-100) fine-tune trên CASIA-Iris-Thousand train, 30 epoch (344 MB)
#   ../data/v2/metadata.csv        danh sách ảnh + chia tập theo người (KHÔNG chứa ảnh; ảnh CASIA tự tải: scripts/download_dataset.py)
# Trọng số ArcIris GỐC (models/arciris/ResNet100_154000.pt, chỉ cần khi fine-tune lại) tải từ repo của CVRL:
#   https://github.com/CVRL/OpenSourceIrisRecognition/tree/main/methods/ArcIris/Python
# Cần: pip install gdown. Thư mục Drive: https://drive.google.com/drive/folders/1VsCMiZU__usb0pnz0W7DvrEE7J_xvvLY
set -e
cd "$(dirname "$0")/.."
command -v gdown >/dev/null || { echo "thiếu gdown: pip install gdown"; exit 1; }
get() { [ -s "$2" ] && { echo "đã có $2"; return; }; mkdir -p "$(dirname "$2")"; echo "tải → $2"; gdown --continue -O "$2" "$1"; }
get 1b4JZhMeIDFhVRpUk7hpuRXDGJ-J9o5zR models/seg/unetpp_mbv2.pth
get 1yAdk4kYk0B8MMB3ifxR4m9_LR30TKzaV models/arciris_ft/best.pth
get 1E9OQ3VqOFLzHRHLFxsT3xdE7-Lt33SE5 ../data/v2/metadata.csv
