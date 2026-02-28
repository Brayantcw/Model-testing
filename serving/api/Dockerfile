FROM python:3.10-slim

WORKDIR /app

# Install deps
COPY serving/api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code
COPY serving/api/ ./serving/api/
COPY models/ ./models/

ENV PYTHONPATH=/app
ENV PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "serving.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
