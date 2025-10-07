# Dockerfile
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TRANSFORMERS_CACHE=/hf_cache \
    HF_HOME=/hf_cache

WORKDIR /app

# kopiera dependencies och installera
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# kopiera träningsscriptet
COPY hf_train.py .

# standardkommando
CMD ["python", "hf_train.py"]
