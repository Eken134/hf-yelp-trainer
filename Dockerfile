# Dockerfile (relevanta rader)
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TRANSFORMERS_CACHE=/hf_cache \
    HF_HOME=/hf_cache

WORKDIR /app

COPY requirements.txt .

# Uppgradera pip/setuptools/wheel, installera torch från CPU-index, sen övriga krav
RUN pip install --upgrade pip setuptools wheel && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install -r requirements.txt

COPY hf_train.py .

CMD ["python", "hf_train.py"]
