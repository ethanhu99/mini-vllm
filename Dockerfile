# The CUDA-enabled Torch wheel installs its user-space CUDA libraries.
FROM python:3.11.18-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

RUN python -m pip --version \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu132 \
        'torch==2.15.0+cu132'

COPY pyproject.toml README.md ./
COPY requirements-docker.txt ./
COPY api ./api
COPY engine ./engine
COPY cache ./cache
COPY monitoring ./monitoring
RUN python -m pip install --no-cache-dir --constraint requirements-docker.txt . \
    && python -m pip check

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
