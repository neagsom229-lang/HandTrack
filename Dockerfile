# GPU image (CUDA 12.4 / cuDNN runtime + PyTorch).
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    MODEL_WEIGHTS=yolo11n.pt \
    IMGSZ=480 \
    DEVICE=cuda \
    MAX_SESSIONS=8

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements-server.txt ./
RUN pip install -r requirements-server.txt \
 && python -c "import torch, torchvision; assert torch.__version__.startswith('2.5.1'), torch.__version__; assert torchvision.__version__.startswith('0.20'), torchvision.__version__"

COPY . .

# Bake the default weights into the image so a cold container needs no network.
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"

RUN useradd --create-home --uid 10001 retrolens \
 && chown -R retrolens:retrolens /app
USER retrolens

EXPOSE 8000
RUN pip install --no-cache-dir scipy>=1.10

CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips=* --ws-max-size 4194304"]
