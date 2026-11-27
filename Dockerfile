FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONIOENCODING=utf-8
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY evals ./evals
COPY scripts ./scripts
COPY sample_data ./sample_data

RUN pip install ".[faiss,pdf,charts,postgres,ui]"
RUN finreport index

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["finreport", "serve"]
