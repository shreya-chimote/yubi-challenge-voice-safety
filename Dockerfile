FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY policies/ ./policies/
COPY src/ ./src/
COPY tests/ ./tests/
COPY pyproject.toml README.md SUBMISSION.md ./

CMD ["sh", "-c", "python -m pytest -v && python -m src.cli run-benchmark --calls 100000 --workers 4"]
