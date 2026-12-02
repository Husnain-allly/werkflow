# WerkFlow API for a Hugging Face Space (Docker SDK, free CPU tier).
# No database: vectors are loaded from data/deploy, drafts live in memory (demo mode).
# The LLM is Groq (GROQ_API_KEY is a Space secret).
FROM python:3.12-slim

RUN useradd -m -u 1000 user
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/app/.hf-cache

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .

# Corpus (public TechQA benchmark) and the embedding model are fetched at build time.
COPY scripts/download_techqa.py ./scripts/
RUN python scripts/download_techqa.py \
 && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY artifacts ./artifacts
COPY results ./results
COPY data/deploy ./data/deploy
RUN chown -R user /app
USER user

ENV WERKFLOW_BACKEND=memory \
    WERKFLOW_DEMO=1 \
    WERKFLOW_LLM=groq \
    WERKFLOW_RATE_LIMIT=8/60 \
    WERKFLOW_DAILY_LIMIT=400 \
    WERKFLOW_CORS=*

EXPOSE 7860
CMD ["uvicorn", "werkflow.api.app:app", "--host", "0.0.0.0", "--port", "7860"]
