# Nhận dạng mống mắt tập mở (NIR) — project môn Deep Learning

Hướng dẫn cài và chạy demo / đánh giá trên **Linux, macOS và Windows**. Các lệnh `python ...` giống nhau trên cả ba hệ;
chỗ nào khác nhau thì ghi riêng. Phương pháp và kết quả xem `report/report_dl.pdf`.

Cần **Python ≥ 3.10** và **Git**. Trên Windows dùng PowerShell hoặc Git Bash.

## 1. Cài đặt

```bash
git clone https://github.com/dson19/DL.git
cd DL
python -m venv .venv            # macOS / Linux nếu không có lệnh python: python3 -m venv .venv
```

Kích hoạt môi trường ảo (mỗi lần mở terminal mới):

| Hệ | Lệnh |
|---|---|
| Linux / macOS | `source .venv/bin/activate` |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows Git Bash | `source .venv/Scripts/activate` |

> PowerShell báo "running scripts is disabled": chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` một lần rồi kích hoạt lại.

Cài thư viện (chạy trong thư mục `src`):

```bash
cd src
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Muốn chạy GPU NVIDIA: cài torch bản CUDA theo [pytorch.org](https://pytorch.org/get-started/locally/) **trước** lệnh
`pip install -r`. Không có GPU thì bỏ qua, mọi thứ vẫn chạy trên CPU.

## 2. Tải trọng số

Trọng số segmentation (UNet++, 27 MB), ArcIris fine-tune (344 MB) và `metadata.csv` (danh sách ảnh + chia tập) tải từ
Google Drive. Chạy trong `src`:

**Linux / macOS / Windows Git Bash**

```bash
bash scripts/download_weights.sh
```

**Windows PowerShell**

```powershell
gdown --continue -O models/seg/unetpp_mbv2.pth 1b4JZhMeIDFhVRpUk7hpuRXDGJ-J9o5zR
gdown --continue -O models/arciris_ft/best.pth 1yAdk4kYk0B8MMB3ifxR4m9_LR30TKzaV
gdown --continue -O ../data/v2/metadata.csv 1E9OQ3VqOFLzHRHLFxsT3xdE7-Lt33SE5
```

Nếu `gdown` báo lỗi quota, mở [thư mục Drive](https://drive.google.com/drive/folders/1VsCMiZU__usb0pnz0W7DvrEE7J_xvvLY),
tải tay rồi đặt đúng các đường dẫn trên.

## 3. Tải dữ liệu

Repo **không** chứa ảnh CASIA (giấy phép CASIA không cho phân phối lại). Tải CASIA-Iris-Thousand (khoảng 0.5 GB) về
`data/v2/raw/casia_thousand/`, chạy trong `src`, chỉ cần lần đầu:

```bash
python scripts/download_dataset.py
```

Script tự kiểm tra đủ 1000 người × 2 mắt × 10 ảnh. Nếu đã có sẵn bộ ảnh, chép nội dung thư mục `CASIA-Iris-Thousand`
(các thư mục `000` … `999`) vào `data/v2/raw/casia_thousand/`.

## 4. Chạy

Mọi lệnh chạy trong `src`, môi trường ảo đã kích hoạt.

**Demo giao diện (Gradio)**, rồi mở http://localhost:7860:

```bash
python scripts/demo.py --port 7860
```

Lần đầu demo dựng gallery 30 người của Thousand test (vài phút trên CPU), các lần sau nạp lại từ `demo/`.

**Demo dòng lệnh** (khi không mở được giao diện):

```bash
python scripts/demo_cli.py build-gallery                 # đăng ký 30 người Thousand test
python scripts/demo_cli.py examples                      # in vài ảnh để thử (đúng người / người lạ)
python scripts/demo_cli.py identify <đường dẫn ảnh>     # nhận dạng 1 ảnh
```

**Đánh giá lại** (nên có GPU; bước normalize chỉ chạy một lần cho 20 000 ảnh):

```bash
python scripts/normalize_all.py                          # segment + fit + rubber sheet → data/v2/processed/
python scripts/eval_embedder.py models/arciris_ft --sets val thousand_test --out eval_local.json
```

Kết quả (FNIR @ FPIR 1%, EER, Rank-1, …) ghi vào `models/arciris_ft/eval_local.json`.

**Kiểm tra cài đặt:**

```bash
python -m pytest tests
```

## 5. Chạy bằng Docker (CPU)

Không cần cài Python, chỉ cần Docker và thư mục `data/` có ảnh CASIA như bước 3. Chạy ở gốc repo:

```bash
docker build -t iris-dl .
docker run --rm -p 7860:7860 -v "$(pwd)/data:/app/data" iris-dl      # Linux / macOS / Git Bash
docker run --rm -p 7860:7860 -v "${PWD}/data:/app/data" iris-dl      # Windows PowerShell
```

Rồi mở http://localhost:7860.

## Trích dẫn

- Embedder ArcIris (iResNet-100) và trọng số pretrain: [CVRL OpenSourceIrisRecognition](https://github.com/CVRL/OpenSourceIrisRecognition)
  (University of Notre Dame); chỉ dùng cho nghiên cứu, cần trích dẫn nguồn.
- Dữ liệu: CASIA-Iris-Thousand (CASIA, Chinese Academy of Sciences); nhãn segmentation dựa trên
  [UFPR iris segmentation annotations](https://web.inf.ufpr.br/vri/databases/iris-segmentation-annotations/).
