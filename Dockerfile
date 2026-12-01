# WerkFlow API. The corpus (data/raw) and fine-tuned models are mounted, not baked in.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/app/.hf-cache

# CPU-only PyTorch: a fraction of the default CUDA build's size.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
# Editable install: code stays in /app/src, so paths to artifacts/ and data/ resolve.
RUN pip install --no-cache-dir -e .

COPY artifacts ./artifacts
COPY scripts ./scripts

RUN useradd --create-home werkflow && mkdir -p /app/.hf-cache && chown -R werkflow /app
USER werkflow

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "werkflow.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
