# Container image for Hugging Face Spaces (Docker SDK) or any container host.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NLTK_DATA=/app/nltk_data \
    PORT=7860

RUN useradd -m -u 1000 appuser
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser . .
RUN python -m nltk.downloader -d /app/nltk_data stopwords && chown -R appuser /app/nltk_data

USER appuser
EXPOSE 7860
HEALTHCHECK --interval=60s --timeout=5s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "gunicorn app:app --workers 1 --threads 4 --timeout 60 --bind 0.0.0.0:${PORT}"]
