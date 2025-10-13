FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TRANSFORMERS_CACHE=/hf_cache \
    HF_HOME=/hf_cache

WORKDIR /app

# Kopiera requirements
COPY requirements.txt .

# Installera pip + CPU-versionen av torch + allt från req.txt
RUN pip install --upgrade pip setuptools wheel && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install -r requirements.txt && \
    python -m pip check

# Kopiera träningsskriptet
COPY hf_train.py .

CMD ["python", "hf_train.py"]
