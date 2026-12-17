# -*- coding: utf-8 -*-
"""
客服 demo v3：RAG + 工具调用 + 流式 + 上下文

跑法（在 C:\\Users\\Administrator\\Desktop\\code 下）：
    python -m uvicorn sse_chat:app --port 8000

v2 → v3 加了什么：
  1. 两张假订单表 + 两个工具（查订单、查物流）
  2. 拿到问题先让模型自己判断：要不要调工具？
       - 要调 → 你的代码去查 → 结果回填 → 再问一遍
       - 不调 → 直接回答
  3. 最终答案仍然是流式吐出来的
  4. 政策类问题（几天发货、能退货吗）照旧走 RAG

一句话记住这个循环：
  发工具清单 → 模型说"我要调 XX" → 你执行 → 把结果塞回去 → 再问一遍 → 直到它不再要工具
"""

import json

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from rag_chat import MODEL, client, retrieve

app = FastAPI()

# ---------------- 假数据（真项目里查数据库） ----------------
ORDERS = {
    "2026120301": {
        "order_id": "2026120301",
        "item": "无线蓝牙耳机",
        "amount": "199.00",
        "status": "已发货",
        "carrier": "顺丰",
        "tracking": "SF1234567890",
        "eta": "明天下午 18 点前",
    },
    "2026120302": {
        "order_id": "2026120302",
        "item": "机械键盘",
        "amount": "329.00",
        "status": "待发货",
        "carrier": "",
        "tracking": "",
        "eta": "48 小时内发出",
    },
}


def get_order(order_id: str):
    o = ORDERS.get(order_id)
    if not o:
        return {"error": "查无此订单"}
    return o


def get_logistics(order_id: str):
    o = ORDERS.get(order_id)
    if not o:
        return {"error": "查无此订单"}
    if not o["tracking"]:
        return {"error": "该订单还没发货，暂无物流信息"}
    return {"carrier": o["carrier"], "tracking": o["tracking"], "eta": o["eta"]}


# ---------------- 工具清单（写给模型看的菜单） ----------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "按订单号查询订单详情：商品、金额、状态",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号，例如 2026120301"}
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_logistics",
            "description": "按订单号查询物流：快递公司、运单号、预计送达",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号"}
                },
                "required": ["order_id"],
            },
        },
    },
]

FUNC_MAP = {"get_order": get_order, "get_logistics": get_logistics}

SYSTEM = (
    "你是电商客服。用户问订单、物流、快递到哪了，用工具查，不要凭空猜。"
    "用户问政策（退货、发货、发票、保修等），只根据【资料】回答，并标注引用编号如[1]。"
    "资料没有、也推断不出的，直接说“资料里没有”，不要编。"
    "回答口语化、简短，不超过 80 字。"
)


class ChatReq(BaseModel):
    messages: list[dict]


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>客服 demo：RAG + 工具 + 流式</title>
<style>
  body { font-family: system-ui, "Microsoft YaHei", sans-serif; max-width: 840px;
         margin: 36px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
  h1 { font-size: 20px; margin-bottom: 2px; }
  .sub { color: #94a3b8; font-size: 13px; margin-bottom: 16px; }
  textarea { width: 100%; height: 60px; padding: 10px; font-size: 15px;
             border-radius: 8px; border: 1px solid #334155; background: #1e293b;
             color: #e2e8f0; box-sizing: border-box; }
  button { margin-top: 8px; padding: 8px 18px; font-size: 15px; border: 0;
           border-radius: 8px; background: #3b82f6; color: white; cursor: pointer; }
  button:disabled { background: #475569; cursor: default; }
  .turn { margin-top: 16px; }
  .q { color: #93c5fd; margin-bottom: 4px; }
  .tool { font-size: 13px; color: #fbbf24; margin: 4px 0; font-family: ui-monospace, Consolas, monospace; }
  .src { font-size: 12.5px; color: #94a3b8; margin: 2px 0 6px; }
  .a { background: #1e293b; padding: 12px 14px; border-radius: 8px; line-height: 1.7;
       white-space: pre-wrap; }
  #meta { margin-top: 12px; font-size: 13px; color: #94a3b8; }
</style>
</head>
<body>
  <h1>客服 demo：RAG + 工具调用 + 流式</h1>
  <div class="sub">订单号试 2026120301 / 2026120302　·　政策类问「几天发货」</div>

  <textarea id="q">我的订单 2026120301 到哪了？</textarea>
  <button id="go">发送</button>
  <div id="log"></div>
  <div id="meta"></div>

<script>
const go = document.getElementById('go');
const log = document.getElementById('log');
const meta = document.getElementById('meta');
const history = [];

go.onclick = async () => {
  const q = document.getElementById('q').value.trim();
  if (!q) return;

  const turn = document.createElement('div');
  turn.className = 'turn';
  turn.innerHTML = '<div class="q"></div><div class="src"></div><div class="a"></div>';
  turn.querySelector('.q').textContent = '问：' + q;
  log.appendChild(turn);

  const srcBox = turn.querySelector('.src');
  const ansBox = turn.querySelector('.a');
  history.push({ role: 'user', content: q });

  go.disabled = true;
  const t0 = performance.now();
  let chunks = 0, chars = 0, firstMs = 0, tools = 0;

  const res = await fetch('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages: history })
  });

  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });

    let i;
    while ((i = buf.indexOf('\\n\\n')) >= 0) {
      const raw = buf.slice(0, i);
      buf = buf.slice(i + 2);
      const line = raw.split('\\n').find(l => l.startsWith('data: '));
      if (!line) continue;
      const payload = line.slice(6);
      if (payload === '[DONE]') continue;

      const obj = JSON.parse(payload);
      if (obj.sources) {
        srcBox.textContent = '依据：' + obj.sources.join('　｜　');
      } else if (obj.tool) {
        tools += 1;
        const d = document.createElement('div');
        d.className = 'tool';
        d.textContent = '🔧 调用了工具 ' + obj.tool.name + ' → ' + obj.tool.result;
        turn.insertBefore(d, ansBox);
      } else if (obj.t) {
        if (!firstMs) firstMs = Math.round(performance.now() - t0);
        ansBox.textContent += obj.t;
        chars += obj.t.length;
        chunks += 1;
      }
    }
  }

  history.push({ role: 'assistant', content: ansBox.textContent });
  const ms = Math.round(performance.now() - t0);
  meta.textContent = `首字 ${firstMs} ms ｜ 全长 ${ms} ms ｜ ${chunks} 包 ｜ ${chars} 字 ｜ 工具 ${tools} 次 ｜ 上下文 ${history.length} 条`;
  go.disabled = false;
};
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


def sse(obj):
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


@app.post("/chat")
def chat(req: ChatReq):
    q = next((m["content"] for m in reversed(req.messages) if m["role"] == "user"), "")

    # 1) 政策类问题先检索，把【资料】塞进 system
    hits = retrieve(q, k=3) if q else []
    context = "\n".join(f"[{i + 1}] {t}" for i, (_, _, t) in enumerate(hits))

    msgs = [{"role": "system", "content": SYSTEM + "\n\n【资料】\n" + context}]
    for m in req.messages[-8:]:
        msgs.append({"role": m["role"], "content": m["content"]})

    def gen():
        if hits:
            yield sse({"sources": [t[:16] + "…" for _, _, t in hits]})

        # 2) 工具循环：最多转 3 圈，防止模型抽风死循环
        for _ in range(3):
            r = client.chat.completions.create(
                model=MODEL, messages=msgs, tools=TOOLS, tool_choice="auto"
            )
            msg = r.choices[0].message
            if not msg.tool_calls:
                break

            msgs.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )

            for tc in msg.tool_calls:
                fn = FUNC_MAP.get(tc.function.name)
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = fn(**args) if fn else {"error": "没有这个工具"}
                yield sse(
                    {
                        "tool": {
                            "name": tc.function.name,
                            "args": args,
                            "result": json.dumps(result, ensure_ascii=False)[:60],
                        }
                    }
                )
                msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        # 3) 最终答案走流式
        stream = client.chat.completions.create(model=MODEL, messages=msgs, stream=True)
        for chunk in stream:
            if not chunk.choices:
                continue
            piece = chunk.choices[0].delta.content
            if piece:
                yield sse({"t": piece})

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
