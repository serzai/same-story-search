FROM python:3.11-slim
WORKDIR /app
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && apt-get clean
COPY requirements.txt .
RUN grep -E '^(numpy|pandas|pyarrow|faiss-cpu|tokenizers|onnxruntime|fastapi|uvicorn)==' requirements.txt > /tmp/serving.txt \
    && python -m pip install --no-cache-dir -r /tmp/serving.txt
COPY samestory samestory
COPY web web
USER 10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "samestory.service:app", "--host", "0.0.0.0", "--port", "8000"]
