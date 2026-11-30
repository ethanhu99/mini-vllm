# Optional deployment image. Start with native WSL2 execution during development.
# Align the CUDA base image with the CUDA-enabled PyTorch wheel you install.
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends python3.11 python3-pip \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY api ./api
COPY engine ./engine
COPY cache ./cache
COPY monitoring ./monitoring
COPY configs ./configs
RUN python3.11 -m pip install --no-cache-dir --upgrade pip \
    && python3.11 -m pip install --no-cache-dir .

EXPOSE 8000
CMD ["python3.11", "-m", "uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
