# Basimage som finns både för x86_64 (amd64) och ARM64
FROM python:3.11-slim

# Miljövariabler: snabba upp pip och Hugging Face cache
ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TRANSFORMERS_CACHE=/hf_cache \
    HF_HOME=/hf_cache

WORKDIR /app

# Kopiera in requirements först för att cacha lager
COPY requirements.txt .

# Uppgradera pip och installera dependencies
# PyTorch hämtas från CPU-index som funkar på alla plattformar
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt

    
# Kopiera träningsscriptet
COPY hf_train.py .

# Startkommando för containern
CMD ["python", "hf_train.py"]
