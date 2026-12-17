# -*- coding: utf-8 -*-
"""向量检索 vs 关键词检索 vs 两者融合 —— 同一批题，同一批资料。"""
import os, sys, importlib.util
import numpy as np
from collections import Counter

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

spec = importlib.util.spec_from_file_location("rc", r"C:\Users\Administrator\Desktop\code\rag_chat.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
SECTIONS = rc.SECTIONS
feats, VOCAB, idf, MATRIX = rc.feats, rc.VOCAB, rc.idf, rc.MATRIX

QUESTIONS = [
    ("买的衣服不想要了能退吗", 0),
    ("付款后多久能发货", 1),
    ("快递三天没动静了怎么办", 2),
    ("退款什么时候能到账", 3),
    ("能开公司抬头的发票吗", 4),
    ("东西坏了保修吗", 13),
    ("会员多少钱一年", 9),
    ("满减券怎么用", 10),
    ("可以用花呗吗", 14),
    ("客服几点上班", 12),
]

def norm(m):
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n

# ---- 关键词路 ----
def kw_scores(q):
    return MATRIX @ norm(np.array([rc.vec(q)]))[0]

# ---- 向量路 ----
def load_embedder():
    from fastembed import TextEmbedding
    cands = ["BAAI/bge-small-zh-v1.5", "BAAI/bge-small-zh", "sentence-transformers/all-MiniLM-L6-v2"]
    last = None
    for name in cands:
        try:
            print("尝试模型:", name, flush=True)
            m = TextEmbedding(model_name=name)
            vecs = list(m.embed(SECTIONS))
            dim = len(vecs[0])
            print(f"模型可用：{name}  维度={dim}  资料条数={len(vecs)}", flush=True)
            return m, norm(np.array(vecs, dtype="float32")), name
        except Exception as e:
            print("失败:", name, str(e)[:120], flush=True)
            last = e
    raise SystemExit(f"没有可用模型: {last}")

emb, VMAT, emb_name = load_embedder()

def vec_scores(q):
    qv = norm(np.array(list(emb.embed([q])), dtype="float32"))[0]
    return VMAT @ qv

def rrf(kw, vec, k=60):
    """两路名次倒数相加"""
    rk = np.argsort(-kw)
    rv = np.argsort(-vec)
    s = np.zeros(len(kw))
    for rank, i in enumerate(rk):
        s[i] += 1.0 / (k + rank)
    for rank, i in enumerate(rv):
        s[i] += 1.0 / (k + rank)
    return s

rows = []
hit_kw = hit_vec = hit_rrf = 0
for q, want in QUESTIONS:
    kw, vec = kw_scores(q), vec_scores(q)
    a = int(np.argmax(kw)); b = int(np.argmax(vec)); c = int(np.argmax(rrf(kw, vec)))
    hit_kw += a == want; hit_vec += b == want; hit_rrf += c == want
    rows.append((q, want, a, b, c, float(kw[a]), float(vec[a])))
    print(f"{q:<22} 该中[{want:>2}] 词→[{a:>2}]{'✓' if a==want else '✗'} "
          f"向→[{b:>2}]{'✓' if b==want else '✗'} 融→[{c:>2}]{'✓' if c==want else '✗'}", flush=True)

n = len(QUESTIONS)
print("\n" + "=" * 46)
print(f"关键词 TL-IDF   Hit@1 = {hit_kw}/{n} = {hit_kw/n:.0%}")
print(f"向量 {emb_name} Hit@1 = {hit_vec}/{n} = {hit_vec/n:.0%}")
print(f"两路融合 RRF    Hit@1 = {hit_rrf}/{n} = {hit_rrf/n:.0%}")
print("=" * 46)

# ======== 第二轮：换个说法、几乎没有共用字的问题 ========
HARD = [
    ("你们几点下班", 12),
    ("你们几点关门", 12),
    ("晚上有人吗", 12),
    ("工作到几点", 12),
    ("不想要了怎么退", 0),
    ("钱什么时候退回来", 3),
    ("东西多久能到", 1),
    ("开票需要多久", 4),
]
print("\n\n第二轮：换说法 / 几乎没有共用字")
print("-" * 46)
hk = hv = hr = 0
for q, want in HARD:
    kw, vec = kw_scores(q), vec_scores(q)
    a = int(np.argmax(kw)); b = int(np.argmax(vec)); c = int(np.argmax(rrf(kw, vec)))
    hk += a == want; hv += b == want; hr += c == want
    print(f"{q:<16} 该中[{want:>2}] 词→[{a:>2}]{'✓' if a==want else '✗'} "
          f"向→[{b:>2}]{'✓' if b==want else '✗'} 融→[{c:>2}]{'✓' if c==want else '✗'}", flush=True)

n2 = len(HARD)
print("-" * 46)
print(f"关键词 TF-IDF   Hit@1 = {hk}/{n2} = {hk/n2:.0%}")
print(f"向量 {emb_name} Hit@1 = {hv}/{n2} = {hv/n2:.0%}")
print(f"两路融合 RRF    Hit@1 = {hr}/{n2} = {hr/n2:.0%}")
print("=" * 46)
