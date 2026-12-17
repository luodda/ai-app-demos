import os
import json
from openai import OpenAI

KEY = os.environ["OPENAI_API_KEY"]
URL  ="https://www.viseapi.com/v1"
MODEL  ="gpt-6.1-sol"

c= OpenAI(api_key=KEY,base_url=URL)

DB={"u001":{"name":"张三","balance":120},
    "u002":{"name":"李四","balance":51}}

def get_balance(user_id):
    u=DB.get(user_id)
    return u if u else {"error":"查无此人"}
def deduct_points(user_id,amount):
    u = DB.get(user_id)
    if not u:
        return {"error": "查无此人"}
    if amount > u["balance"]:
        return {"error": "余额不足", "balance": u["balance"]}
    u["balance"] -= amount
    return {"ok": True, "deducted": amount, "balance": u["balance"]}

tools = [
    {"type": "function", "function": {
        "name": "get_balance",
        "description": "查询某个用户的积分余额",
        "parameters": {"type": "object",
            "properties": {"user_id": {"type": "string", "description": "用户ID，如 u001"}},
            "required": ["user_id"]},
    }},
    {"type": "function", "function": {
        "name": "deduct_points",
        "description": "从某个用户账户扣除积分",
        "parameters": {"type": "object",
            "properties": {"user_id": {"type": "string"}, "amount": {"type": "integer"}},
            "required": ["user_id", "amount"]},
    }},
]

messages = [{"role": "user", "content": "从 u001 扣 20 积分，再告诉我 u002 还剩多少"}]
for step in range(5):
    r=c.chat.completions.create(model=MODEL,messages=messages,tools=tools)
    msg =r.choices[0].message

    if not msg.tool_calls:
        print("回答:",msg.content)
        break

    messages.append({
        "role":"assistant",
        "content":"msg.content",
        "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
    })

    for tc in msg.tool_calls:
        args = json.loads(tc.function.arguments)
        print(">>> 模型请求调用：", tc.function.name, args)
        fname = tc.function.name
        if fname == "get_balance":
            result = get_balance(**args)
        elif fname == "deduct_points":
            result = deduct_points(**args)
        else:
            result = {"error": "没有这个工具"}
        print("<<< 你的代码返回：", result)
        messages.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "content": json.dumps(result, ensure_ascii=False),
        })
