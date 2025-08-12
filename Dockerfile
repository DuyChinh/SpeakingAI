FROM python:3.10-slim

WORKDIR /app

# Cài đặt ffmpeg với tối ưu cho macOS
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Sao chép requirements trước để tận dụng Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Sao chép mã nguồn
COPY . .

# Tạo thư mục cache cho Whisper models
RUN mkdir -p /root/.cache/huggingface/hub

# Mở cổng
EXPOSE 8000

# Tối ưu threads và workers cho CPU-only
ENV OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    NUMEXPR_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    VECLIB_MAXIMUM_THREADS=4

# Chạy ứng dụng với worker phù hợp với macOS
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
