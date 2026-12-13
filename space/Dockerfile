FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    fontconfig && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py cli.py ./
COPY editor/ editor/
COPY static/ static/

RUN useradd -m -u 1000 user && mkdir -p /app/uploads /app/outputs && chown -R user:user /app
USER user

ENV HF_HOME=/tmp/hf HOME=/tmp
EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
