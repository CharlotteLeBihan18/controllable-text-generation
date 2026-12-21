# ---------------------------------------------------------------
# Demo image: the Streamlit app (app.py) on CPU with GPT-2 small.
#
#   docker build -t nlp-project .
#   docker run -p 8501:8501 nlp-project
#
# then open http://localhost:8501
# ---------------------------------------------------------------
FROM python:3.11-slim

# No .pyc files, logs printed straight away, and the Hugging Face models
# cached inside the image (see the download step below).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# 1. PyTorch, CPU-only build. The default PyPI wheel bundles CUDA (several
#    GB); the CPU wheel is about 200 MB and is all the demo needs.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --index-url ${TORCH_INDEX_URL} "torch>=2.1"

# 2. The other dependencies. Copied on their own first, so Docker reuses this
#    layer when only the code changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# 3. Download GPT-2 small and the DistilBERT judge at build time, so the
#    container starts quickly and works without internet. Build with
#    --build-arg PRELOAD_MODELS=false to skip this (they are then downloaded
#    on first use).
ARG PRELOAD_MODELS=true
RUN if [ "$PRELOAD_MODELS" = "true" ]; then python -c "\
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline; \
AutoTokenizer.from_pretrained('gpt2'); AutoModelForCausalLM.from_pretrained('gpt2'); \
pipeline('sentiment-analysis', model='distilbert-base-uncased-finetuned-sst-2-english')"; fi

# 4. The project code (see .dockerignore for what is left out). If
#    checkpoints/ holds trained judges, they are copied in too; otherwise
#    the app downloads them from the URL in configs/config.yaml.
COPY . .

# Run as a normal user rather than root.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501

# Lets `docker ps` show whether the app is up.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
