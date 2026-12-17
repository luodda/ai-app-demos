import os
# -*- coding: utf-8 -*-
"""
最小的 RAG：切块 -> 向量化 -> 建索引 -> 检索 -> 拼 prompt 回答

两种检索方式，脚本自动选：
  A. 真向量（需要支持 embeddings 的 key）：填 EMB_KEY / EMB_URL
  B. 本地 TF-IDF 关键词检索（不联网，谁都能跑）

你现在的 viseapi 中转站没有 embeddings 通道，所以走 B。
"""
import numpy as np
from openai import OpenAI

KEY = os.environ["OPENAI_API_KEY"]
URL = "https://www.viseapi.com/v1"
MODEL = "gpt-6.1-sol"

# 想走真向量检索：换一个支持 embeddings 的服务，把下面两行填上就行
EMB_KEY = ""
EMB_URL = ""
EMB_MODEL = "BAAI/bge-m3"

c = OpenAI(api_key=KEY, base_url=URL)

DOCS = [
    "退货政策：签收后 7 天内可无理由退货，商品需吊牌完整、未使用。退货运费由买家承担，质量问题由卖家承担。",
    "发货时效：现货订单 48 小时内发出，预售款按商品页标注时间发货，节假日顺延。",
    "发票说明：支持开具电子普通发票，下单时在备注填写公司名称与税号，发货后 3 个工作日内发送到预留邮箱。",
    "售后维修：保修期内非人为损坏免费维修，人为损坏收取材料费。寄回前请先联系客服登记。",
]
QUESTION = "我买的东西不想要了，能退吗？"
K = 2

try:
    import faiss
    HAVE_FAISS = True
except Exception:
    HAVE_FAISS = False


def norm(V):
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


# ---------------- A. 真向量检索 ----------------
def embed(texts):
    ec = OpenAI(api_key=EMB_KEY, base_url=EMB_URL)
    r = ec.embeddings.create(model=EMB_MODEL, input=texts)
    return np.array([d.embedding for d in r.data], dtype="float32")


def retrieve_embedding(q, docs, k):
    E = norm(embed(docs))
    qv = norm(embed([q]))
    if HAVE_FAISS:
        index = faiss.IndexFlatIP(E.shape[1])          # 归一化后 内积 = 余弦相似度
        index.add(E)
        scores, idx = index.search(qv, k)
        return [(float(scores[0][j]), docs[idx[0][j]]) for j in range(k)]
    sims = E @ qv[0]
    order = np.argsort(-sims)[:k]
    return [(float(sims[i]), docs[i]) for i in order]


# ---------------- B. 本地 TF-IDF（字 1-gram + 2-gram） ----------------
from collections import Counter


def grams(t, n):
    t = t.replace(" ", "")
    return Counter(t[i:i + n] for i in range(max(1, len(t) - n + 1)))


def feats(t):
    f = Counter()
    f.update(grams(t, 1))
    f.update(grams(t, 2))
    return f


def retrieve_local(q, docs, k):
    corpus = docs + [q]
    df = Counter()
    for d in corpus:
        df.update(set(feats(d)))
    idf = {g: np.log((1 + len(corpus)) / (1 + v)) + 1 for g, v in df.items()}
    vocab = {g: i for i, g in enumerate(idf)}

    def vec(t):
        v = np.zeros(len(vocab), dtype="float32")
        for g, n in feats(t).items():
            if g in vocab:
                v[vocab[g]] = n * idf[g]
        return v

    V = norm(np.array([vec(d) for d in docs]))
    qv = norm(np.array([vec(q)]))
    sims = V @ qv[0]
    order = np.argsort(-sims)[:k]
    return [(float(sims[i]), docs[i]) for i in order]


# ---------------- 检索 ----------------
if EMB_KEY:
    try:
        hits = retrieve_embedding(QUESTION, DOCS, K)
        used = "真向量 embedding" + (" + faiss" if HAVE_FAISS else " + numpy")
    except Exception as e:
        print("embedding 不可用：", type(e).__name__, str(e)[:150])
        hits = retrieve_local(QUESTION, DOCS, K)
        used = "TF-IDF + numpy（降级）"
else:
    hits = retrieve_local(QUESTION, DOCS, K)
    used = "TF-IDF + numpy（逐字匹配，不认近义词）"

print("检索方式：", used)
print("问题：", QUESTION)
for i, (s, t) in enumerate(hits):
    print(f"  命中{i+1}  相似度 {s:.3f}  {t}")

context = "\n".join(f"[{i+1}] {t}" for i, (s, t) in enumerate(hits))
prompt = f"""你是电商客服，只能依据下面的资料回答，资料里没有的信息就说不知道，不要编。

资料：
{context}

问题：{QUESTION}"""

r = c.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}])
print("\n回答：", r.choices[0].message.content)
