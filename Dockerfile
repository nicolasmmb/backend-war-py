FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN pip install --no-cache-dir fastapi uvicorn numpy

COPY main.py /app/main.py
COPY resources /app/resources
COPY vectors.npy /app/vectors.npy
COPY labels.npy /app/labels.npy

EXPOSE 9999

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "9999", "--workers", "1", "--no-access-log"]
