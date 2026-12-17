# -*- coding: utf-8 -*-
"""
完整的 RAG 问答器（最小版）：
  建库：切块 -> 向量化 -> 存索引
  查询：问题向量化 -> 检索 top-k -> 拼 prompt -> 调模型作答 -> 打印引用了哪几段
配置直接复用 text.py 里的 KEY / URL / MODEL，不用重复填。
"""
import os
import re
import numpy as np
from collections import Counter
from openai import OpenAI

# ---------- 0. 配置：优先环境变量（容器/服务器用这个），其次本地 text.py ----------
# 为什么用环境变量：密钥不该进镜像、不该进 git。容器里由 docker compose 注入。
def _load_cfg():
    env_key = os.getenv("OPENAI_API_KEY")
    env_url = os.getenv("OPENAI_BASE_URL")
    env_model = os.getenv("OPENAI_MODEL")
    if env_key and env_url and env_model:
        return env_key, env_url, env_model
    cfg = open(r"C:\Users\Administrator\Desktop\code\text.py", encoding="utf-8").read()
    return (
        re.search(r'KEY\s*=\s*"([^"]+)"', cfg).group(1),
        re.search(r'URL\s*=\s*"([^"]+)"', cfg).group(1),
        re.search(r'MODEL\s*=\s*"([^"]+)"', cfg).group(1),
    )


KEY, URL, MODEL = _load_cfg()
client = OpenAI(api_key=KEY, base_url=URL)

# ---------- 1. 资料（真实项目里这是从文件/数据库读出来的） ----------
DOC = """【退货政策】签收后 7 天内可无理由退货，商品需吊牌完整、未使用、不影响二次销售。退货运费由买家承担，质量问题由卖家承担。
【发货时效】现货订单 48 小时内发出，预售款按商品页标注时间发货，节假日顺延。
【物流跟踪】订单发货后可在"我的订单"查看物流单号，48 小时无更新可联系客服核查，快递丢件按实际支付金额赔付。
【退款到账】退款审核通过后 1-3 个工作日退回原支付账户，银行卡可能延迟至 5 个工作日。
【发票说明】支持开具电子普通发票，下单时在备注填写公司名称与税号，纸质发票需单独申请并邮寄。
【价格保护】商品签收后 15 天内降价可申请补差价，同一商品同一链接，需提供截图，每人每单限一次。
【门店自提】下单时选择"到店自提"，凭订单号与手机号到指定门店取货，需在 7 天内取走，超时订单自动取消。
【企业采购】单笔满 5000 元可开企业账号，享受月结与专属客服，需提供营业执照与开票信息。
【以旧换新】旧机需为同品类且能正常开机，估价后抵扣新机款，旧机寄回运费由平台承担。
【会员积分】消费 1 元得 1 积分，积分可在下单时抵扣，100 积分抵 1 元，积分有效期一年。
【优惠券】优惠券不可叠加使用，满减券与折扣券二选一，过期不补发，退款时优惠券不退回。
【售后维修】保修期内非人为损坏免费维修，人为损坏收取配件成本费，寄修需先在线申请工单。
【客服时间】在线客服工作时间为每天 9:00-21:00，节假日正常服务，夜间可留言次日回复。
【商品保修】电子产品整机保修一年，主要部件保修两年，保修卡与发票为凭证，人为损坏不在保修范围。
【支付方式】支持微信、支付宝、银行卡、花呗分期，暂不支持货到付款。"""

SECTIONS = [s.strip() + "。" for s in DOC.split("\n") if s.strip()]

# ---------- 2. 切块 + 向量化 + 建索引 ----------
def feats(text):
    """1-gram + 2-gram 字符特征"""
    t = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", text)
    f = Counter(t)
    for i in range(len(t) - 1):
        f[t[i:i + 2]] += 1
    return f

def norm(m):
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n

df = Counter()
for s in SECTIONS:
    df.update(set(feats(s)))
idf = {g: np.log((1 + len(SECTIONS)) / (1 + v)) + 1 for g, v in df.items()}
VOCAB = {g: i for i, g in enumerate(idf)}

def vec(text):
    v = np.zeros(len(VOCAB), dtype="float32")
    for g, n in feats(text).items():
        if g in VOCAB:
            v[VOCAB[g]] = n * idf[g]
    return v

MATRIX = norm(np.array([vec(s) for s in SECTIONS]))   # 建库，一次算完

# ---------- 2.5 向量（语义）检索：本地 bge 模型，失败则退回关键词 ----------
EMB = None
VMAT = None
try:
    from fastembed import TextEmbedding
    _m = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5")
    VMAT = norm(np.array(list(_m.embed(SECTIONS)), dtype="float32"))
    EMB = _m
except Exception as e:
    print(f"[提示] 向量模型不可用（{str(e)[:60]}），退回关键词检索。")

# ---------- 3. 检索 ----------
def retrieve(q, k=3):
    if EMB is not None:
        qv = norm(np.array(list(EMB.embed([q])), dtype="float32"))[0]
        sims = VMAT @ qv
    else:
        sims = MATRIX @ norm(np.array([vec(q)]))[0]
    order = np.argsort(-sims)[:k]
    return [(float(sims[i]), int(i), SECTIONS[int(i)]) for i in order]

# ---------- 4. 拼 prompt + 调模型 ----------
SYSTEM = (
    "你是电商客服。只根据【资料】回答，不许用资料以外的知识。"
    "每条结论后面用方括号标注引用的资料编号，例如[1]。"
    "资料里没有直接写明、但能由资料合理推断出来的，可以回答，并说明依据。"
    "资料完全没提到、也推断不出的，直接回答“资料里没有”，不要猜。"
)

def ask(q, k=3):
    hits = retrieve(q, k)
    context = "\n".join(f"[{i+1}] {t}" for i, (_, _, t) in enumerate(hits))
    r = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"【资料】\n{context}\n\n【问题】{q}"},
        ],
    )
    return hits, r.choices[0].message.content

# ---------- 5. 交互 ----------
if __name__ == "__main__":
    print(f"建库完成：{len(SECTIONS)} 段资料，词表 {len(VOCAB)} 个特征。")
    print("输入问题回车提问，直接回车或输入 q 退出。\n")
    while True:
        try:
            q = input("问> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("q", "quit", "exit"):
            break
        hits, ans = ask(q)
        print("  --- 检索到的 3 段 ---")
        for i, (s, idx, t) in enumerate(hits):
            print(f"  [{i+1}] {s:.3f}  {t[:26]}…")
        print("  --- 回答 ---")
        print("  " + ans.replace("\n", "\n  "))
        print()
