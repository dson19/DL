# Demo nhận dạng mống mắt (ArcIris fine-tune + IrisCode), chạy CPU.
# Build:  docker build -t iris-dl .
# Chạy:   docker run --rm -p 7860:7860 -v /đường/dẫn/data:/app/data iris-dl     → http://localhost:7860
# /app/data phải có cấu trúc như data/ của repo (v2/metadata.csv, v2/raw/casia_thousand, v2/processed/...).
# Ảnh CASIA KHÔNG nằm trong image (giấy phép CASIA cấm phân phối lại) — tự tải từ CASIA rồi gắn vào bằng -v.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app/src
COPY src/requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir $(grep -v -E "^(#|torch|pytest)" requirements.txt | tr '\n' ' ')
COPY src/scripts/download_weights.sh scripts/download_weights.sh
RUN bash scripts/download_weights.sh
COPY src/ .
RUN pip install --no-cache-dir --no-deps -e .
EXPOSE 7860
CMD ["python", "scripts/demo.py", "--host", "0.0.0.0", "--port", "7860"]
