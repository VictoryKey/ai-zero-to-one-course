# 轻量Dockerfile（示例）
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY 07_deployment_mlop /app/07_deployment_mlop

EXPOSE 8000
CMD ["uvicorn", "07_deployment_mlop.fastapi_app.main:app", "--host", "0.0.0.0", "--port", "8000"]
