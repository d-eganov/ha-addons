FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/opt/models/yolov8n.onnx \
    OPTIONS_PATH=/data/options.json \
    ALLOWED_ROOT=/share \
    PORT=8000

WORKDIR /opt/person-filter

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY download_model.py .
RUN python3 download_model.py /opt/models/yolov8n.onnx

COPY app ./app

EXPOSE 8000

CMD ["python3", "-m", "app.server"]
