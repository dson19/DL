#!/bin/bash
# Tải trọng số dùng cho demo / đánh giá từ GitHub Release của repo (không commit vào git vì > 100 MB).
#   models/seg/unetpp_mbv2.pth     UNet++ MobileNetV2 segmentation 3 lớp (27 MB)
#   models/arciris_ft/best.pth     ArcIris (iResNet-100) fine-tune trên CASIA-Iris-Thousand train (344 MB)
# Trọng số ArcIris GỐC (models/arciris/ResNet100_154000.pt, chỉ cần khi fine-tune lại) tải từ repo của CVRL:
#   https://github.com/CVRL/OpenSourceIrisRecognition/tree/main/methods/ArcIris/Python
set -e
cd "$(dirname "$0")/.."
URL=${WEIGHTS_URL:-https://github.com/dson19/DL/releases/download/v1.0}
get() { [ -s "$2" ] && { echo "đã có $2"; return; }; mkdir -p "$(dirname "$2")"; echo "tải $1 → $2"; curl -fL --retry 3 -o "$2" "$URL/$1"; }
get unetpp_mbv2.pth models/seg/unetpp_mbv2.pth
get arciris_ft.pth models/arciris_ft/best.pth
