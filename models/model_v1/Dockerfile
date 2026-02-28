FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy model artifacts from the build context (run from repo root)
COPY models/artifacts/v1/ /app/artifacts/v1/
COPY models/model_v1/model.py /app/model.py

ENV MODEL_VERSION=v1
ENV ARTIFACTS_DIR=/app/artifacts/v1

EXPOSE 8080

CMD ["python", "-c", "from model import ModelV1; m = ModelV1(); print('Model v1 loaded OK')"]
