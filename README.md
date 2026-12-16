# Nhận dạng mống mắt tập mở (NIR), project môn Deep Learning

Hệ thống nhận dạng mống mắt 1:N tập mở trên ảnh hồng ngoại gần (CASIA-Iris-Thousand):
CLAHE → segmentation UNet++ (MobileNetV2) → fit hai đường tròn + QC → rubber sheet →
embedder (ArcIris fine-tune) + IrisCode log-Gabor → fusion điểm z.

Mọi embedder nhận cùng một kiểu đầu vào: dải đã chuẩn hoá về $[-1, 1]$ theo công thức `(x/255 − 0.5)/0.5`, không che vùng noise.

## Cấu trúc

```
src/
  iris/            thư viện: tiền xử lý, segmentation, normalize, IrisCode, embedder, đánh giá, pipeline
  scripts/         train / đánh giá / normalize_all / demo (Gradio) / demo_cli
  configs/         base.yaml + cấu hình ablation (embed/, seg/)
  models/          config + eval.json của model demo; trọng số tải bằng scripts/download_weights.sh
  notebook/        notebook khảo sát dữ liệu, segmentation, normalize, embedder
  tests/           pytest
report/            báo cáo LaTeX (report_dl.tex) + make_figures.py
Dockerfile         demo chạy CPU
```

## Cài đặt

Tạo môi trường ảo (venv) ở gốc repo. Thư mục venv không đưa lên git (đã có trong `.gitignore`), mỗi máy tự tạo một lần. Cần Python ≥ 3.10.

```bash
python -m venv .venv
source .venv/bin/activate             # Windows (PowerShell): .venv\Scripts\Activate.ps1  |  Git Bash: source .venv/Scripts/activate
pip install -U pip
# torch: muốn chạy GPU thì cài bản CUDA theo https://pytorch.org trước bước dưới; không thì pip tự cài bản mặc định
cd src
pip install -r requirements.txt && pip install -e .
bash scripts/download_weights.sh      # UNet++ segmentation + ArcIris fine-tune + data/v2/metadata.csv (Google Drive, cần gdown)
```

## Dữ liệu

Repo **không** chứa ảnh CASIA, vì giấy phép CASIA không cho phân phối lại. Bạn cần tự tải CASIA-Iris-Thousand từ CASIA,
rồi đặt vào `data/` (cùng cấp với `src/`) theo cấu trúc trong `src/configs/base.yaml`:
`data/v2/raw/casia_thousand/...`, sau đó chạy `scripts/make_metadata.py` và `scripts/normalize_all.py`.

## Chạy

```bash
cd src
python scripts/train_embedder.py configs/embed/arciris_ft.yaml     # fine-tune ArcIris
python scripts/eval_embedder.py runs/embed/<tên run>              # đánh giá FNIR@FPIR 1%, EER, Rank-1
python scripts/demo.py --port 7860                                # demo Gradio
pytest tests
```

Chạy bằng Docker:

```bash
docker build -t iris-dl .
docker run --rm -p 7860:7860 -v /đường/dẫn/data:/app/data iris-dl    # http://localhost:7860
```

## Trích dẫn

Embedder ArcIris (`src/iris/embedder/arciris_net.py`) lấy kiến trúc iResNet-100 và trọng số pretrain từ
[CVRL OpenSourceIrisRecognition](https://github.com/CVRL/OpenSourceIrisRecognition) (University of Notre Dame).
Phần mềm này chỉ được dùng cho nghiên cứu và phải trích dẫn nguồn; muốn dùng cho mục đích thương mại thì cần liên hệ CVRL.
Trọng số pretrain gốc (`ResNet100_154000.pt`) tải từ repo của CVRL.

Dữ liệu: CASIA-Iris-Thousand (CASIA, Chinese Academy of Sciences); nhãn segmentation dựa trên UFPR.
