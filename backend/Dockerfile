FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf-cache \
    TRANSFORMERS_CACHE=/opt/hf-cache \
    SENTENCE_TRANSFORMERS_HOME=/opt/hf-cache

WORKDIR /app

# Toolchain for building tokenizers/onnx wheels + curl for healthcheck
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .
RUN pip install --no-cache-dir --retries 10 --timeout 120 -r requirements-docker.txt

# Bake the local embedding + rerank models into the image so runtime needs no
# internet. Kept before COPY app so app edits don't invalidate this layer.
# Model names mirror Settings defaults in app/core/config.py.
RUN python -c "from langchain_huggingface import HuggingFaceEmbeddings; from sentence_transformers import CrossEncoder; HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2'); print('models cached')"

COPY app ./app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--loop", "asyncio"]
