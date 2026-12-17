# 客服 demo 的服务镜像
# 构建：docker compose build
# 运行：docker compose up
FROM python:3.13-slim

# 不写 .pyc、日志不打缓冲（容器里看不到日志多半是 buffering 的锅）
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/root/.cache/fastembed \
    HF_ENDPOINT=https://hf-mirror.com

WORKDIR /app

# 先单独拷依赖清单：只要它没变，这一层就走缓存，不用重装几百兆
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# 再拷代码：改代码只重建最后一层
COPY sse_chat.py rag_chat.py ./

EXPOSE 8000

# 0.0.0.0 不能写 127.0.0.1，否则容器外连不上
CMD ["python", "-m", "uvicorn", "sse_chat:app", "--host", "0.0.0.0", "--port", "8000"]
