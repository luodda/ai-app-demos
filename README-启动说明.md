# 客服 demo：怎么跑起来

## 一、本机直接跑（不需要 Docker）

```powershell
cd C:\Users\Administrator\Desktop\code

# 第一次：建虚拟环境 + 装依赖（已做过，换机器才需要）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 起服务
.\.venv\Scripts\python.exe -m uvicorn sse_chat:app --host 127.0.0.1 --port 8000
```

浏览器打开 http://127.0.0.1:8000

配置读哪里：**先读环境变量** `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL`，
三个都没设置才回退去读同目录的 `text.py`（所以你现在直接跑仍然能用）。

## 二、用 Docker 跑（一条命令）

前提：本机装了 Docker Desktop（Windows 需要 WSL2，装的时候会要管理员权限、可能要重启）。
装好之后：

```powershell
cd C:\Users\Administrator\Desktop\code
docker compose up --build
```

浏览器打开 http://127.0.0.1:8000 。停止用 `Ctrl+C`，后台跑用 `docker compose up -d`。

密钥从 `.env` 读，**不进镜像**（`.dockerignore` 已经把 `.env` 和 `text.py` 排除）。
`.env` 内容形如：

```
OPENAI_API_KEY=sk-xxxx
OPENAI_BASE_URL=https://www.viseapi.com/v1
OPENAI_MODEL=gpt-6.1-sol
```

## 三、三个文件各管什么

| 文件 | 作用 |
|---|---|
| `Dockerfile` | 怎么把这个服务做成镜像：Python 3.13 + 依赖 + 代码 + 启动命令 |
| `docker-compose.yml` | 怎么跑这个镜像：端口映射、环境变量、向量模型缓存挂载、健康检查、自动重启 |
| `.dockerignore` | 哪些东西**不进**镜像（密钥、测试脚本、虚拟环境） |

## 四、为什么这么写（面试能讲）

1. **先拷 requirements.txt 再拷代码**：依赖层可缓存，改代码不用重装几百兆。
2. **`--host 0.0.0.0`**：容器内写 127.0.0.1 只在容器里能连，外面连不到。
3. **`PYTHONUNBUFFERED=1`**：不然 `docker logs` 看不到实时日志。
4. **向量模型缓存挂 volume**：fastembed 首次要下 ~90MB（`bge-small-zh-v1.5`），挂出来重建容器不用重下。
5. **密钥走环境变量**：镜像可以随便传，泄露不了 key。
6. **healthcheck**：容器活着不等于服务能用，健康检查才知道。
