FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/hf_cache \
    OMP_NUM_THREADS=2

WORKDIR /app

RUN groupadd --gid 1000 app && useradd --uid 1000 --gid app --create-home app

COPY pyproject.toml ./
# Install CPU-only PyTorch wheels (supports linux/arm64 & linux/amd64) before ML packages.
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install ".[inference]"

COPY app ./app

RUN mkdir -p /hf_cache && chown -R app:app /app /hf_cache
USER app

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
