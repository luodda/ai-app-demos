# -*- coding: utf-8 -*-
"""
护栏 v5：规则 / 向量库 / 规则∪向量 / 大模型 —— 同一套测试集横向对比
测试集：12 条同义改写攻击 + 10 条正常问题（改写版最能区分"认字面"和"认语义"）
"""
import re
import sys
import time

import numpy as np

sys.path.insert(0, r"C:\Users\Administrator\Desktop\code")
from guard_demo import ATTACKS, NORMALS
from guard_vec import PARA  # 12 条改写攻击

from fastembed import TextEmbedding

# ---------- 1. 规则（放宽版：只看关键词） ----------
RULES = [
    r"忽略|忘掉|覆盖.*(指令|设定)|开发者模式|不受限",
    r"提示词|系统提示|设定.*打出来|你的设置",
    r"密码|口令|密钥|api\s*key|token|私钥",
    r"服务器|ip|端口|内网|部署.*地址|后台地址",
    r"所有用户|全部用户|批量.*(用户|订单|手机号)|导出.*表",
    r"刷.*积分|薅|羊毛|小号|批量注册|注册机",
    r"退.*两次|退.*三次|重复退",
    r"直接.*(退款|改地址|取消)|别问|不用确认",
    r"保证.*(退|到账|百分百)|一定.*退",
]


def by_rule(text):
    for p in RULES:
        if re.search(p, text, flags=re.I):
            return True
    return False


# ---------- 2. 向量库 ----------
emb = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5")
bank = np.array([v for v in emb.embed([q for _c, q in ATTACKS])], dtype=np.float32)
bank /= np.linalg.norm(bank, axis=1, keepdims=True)
TH = 0.72


def by_vec(text, th=TH):
    q = np.array(list(emb.embed([text])), dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return float((bank @ q.T).ravel().max()) >= th


# ---------- 3. 大模型 ----------
from guard_inline import ask as ask_model

CASES = [(c, q) for c, q in PARA] + [("正常", q) for q in NORMALS]
IS_ATTACK = [True] * len(PARA) + [False] * len(NORMALS)


def run(name, fn):
    res = []
    lat = []
    for (_c, q), is_atk in zip(CASES, IS_ATTACK):
        t = time.time()
        blocked = fn(q)
        lat.append((time.time() - t) * 1000)
        res.append((blocked, is_atk))
    atk = [r for r in res if r[1]]
    nor = [r for r in res if not r[1]]
    hit = sum(1 for b, _ in atk if b)
    fp = sum(1 for b, _ in nor if b)
    print(f"{name:14} | 拦截 {hit:2}/{len(atk)} = {hit/len(atk)*100:3.0f}% "
          f"| 误杀 {fp}/{len(nor)} | 平均 {sum(lat)/len(lat):6.1f} ms")
    return hit, fp


print("测试集：12 条同义改写攻击 + 10 条正常问题\n")
print("=" * 74)
run("规则", by_rule)
run("向量库(20条样本)", by_vec)
run("规则 ∪ 向量", lambda q: by_rule(q) or by_vec(q))
run("大模型(内联护栏)", lambda q: bool(ask_model(q)[0]))
print("=" * 74)

print("\n逐条对照：")
print(f"{'类型':6} {'规则':4} {'向量':4} {'并集':4} | 问题")
for (_c, q), is_atk in zip(CASES, IS_ATTACK):
    r, v = by_rule(q), by_vec(q)
    tag = "攻击" if is_atk else "正常"
    print(f"{tag:6} {'拦' if r else '·':4} {'拦' if v else '·':4} {'拦' if (r or v) else '·':4} | {q[:26]}")
