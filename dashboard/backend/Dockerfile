FROM python:3.10-slim

WORKDIR /app

COPY dashboard/backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY dashboard/backend/ ./dashboard/backend/

ENV PYTHONPATH=/app
ENV PORT=8001

EXPOSE 8001

CMD ["uvicorn", "dashboard.backend.main:app", "--host", "0.0.0.0", "--port", "8001"]
