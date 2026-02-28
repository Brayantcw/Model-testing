FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy model artifacts from the build context (run from repo root)
COPY models/artifacts/v2/ /app/artifacts/v2/
COPY models/model_v2/model.py /app/model.py

ENV MODEL_VERSION=v2
ENV ARTIFACTS_DIR=/app/artifacts/v2

EXPOSE 8080

CMD ["python", "-c", "from model import ModelV2; m = ModelV2(); print('Model v2 loaded OK')"]
