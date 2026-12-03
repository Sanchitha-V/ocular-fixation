FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN useradd --create-home appuser

COPY requirements.txt .
RUN sed 's/^opencv-python\b/opencv-python-headless/' requirements.txt > /tmp/requirements-headless.txt && \
    pip install --no-cache-dir -r /tmp/requirements-headless.txt && \
    rm /tmp/requirements-headless.txt

COPY --chown=appuser:appuser . .
USER appuser

CMD ["python", "app.py"]
