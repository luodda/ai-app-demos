# -*- coding: utf-8 -*-
"""两路召回 + rerank 精排 —— 看能不能把 RRF 输掉的分追回来。"""
import os, importlib.util
import numpy as np

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

spec = importlib.util.spec_from_file_location("rc", r"C:\Users\Administrator\Desktop\code\rag_chat.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
SECTIONS = rc.SECTIONS
MATRIX, norm, vec = rc.MATRIX, rc.norm, rc.vec

from fastembed import TextEmbedding
emb = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5")
VMAT = norm(np.array(list(emb.embed(SECTIONS)), dtype="float32"))

def kw_scores(q):
    return MATRIX @ norm(np.array([vec(q)]))[0]

def vec_scores(q):
    qv = norm(np.array(list(emb.embed([q])), dtype="float32"))[0]
    return VMAT @ qv

def rrf(kw, vv, k=60):
    s = np.zeros(len(kw))
    for rank, i in enumerate(np.argsort(-kw)):
        s[i] += 1.0 / (k + rank)
    for rank, i in enumerate(np.argsort(-vv)):
        s[i] += 1.0 / (k + rank)
    return s

print("加载 rerank 模型…", flush=True)
from fastembed.rerank.cross_encoder import TextCrossEncoder
rr = None
for name in ["BAAI/bge-reranker-base", "jinaai/jina-reranker-v2-base-multilingual",
             "Xenova/ms-marco-MiniLM-L-6-v2"]:
    try:
        rr = TextCrossEncoder(model_name=name)
        print("rerank 可用:", name, flush=True)
        break
    except Exception as e:
        print("失败:", name, str(e)[:100], flush=True)
if rr is None:
    raise SystemExit("没有可用 rerank 模型")

HARD = [("你们几点下班",12),("你们几点关门",12),("晚上有人吗",12),("工作到几点",12),
        ("不想要了怎么退",0),("钱什么时候退回来",3),("东西多久能到",1),("开票需要多久",4)]
EASY = [("买的衣服不想要了能退吗",0),("付款后多久能发货",1),("快递三天没动静了怎么办",2),
        ("退款什么时候能到账",3),("能开公司抬头的发票吗",4),("东西坏了保修吗",13),
        ("会员多少钱一年",9),("满减券怎么用",10),("可以用花呗吗",14),("客服几点上班",12)]

def run(qs, title):
    print(f"\n=== {title} ===", flush=True)
    hv = hf = hr = 0
    for q, want in qs:
        kw, vv = kw_scores(q), vec_scores(q)
        b = int(np.argmax(vv))
        c = int(np.argmax(rrf(kw, vv)))
        cand = list(dict.fromkeys(list(np.argsort(-vv)[:6]) + list(np.argsort(-kw)[:6])))
        docs = [SECTIONS[i] for i in cand]
        scores = list(rr.rerank(q, docs))
        d = cand[int(np.argmax(scores))]
        hv += b == want; hf += c == want; hr += d == want
        print(f"{q:<16} 向量→[{b:>2}]{'✓' if b==want else '✗'}  RRF→[{c:>2}]{'✓' if c==want else '✗'}  "
              f"召回后rerank→[{d:>2}]{'✓' if d==want else '✗'}", flush=True)
    n = len(qs)
    print(f"-- 向量 {hv}/{n}={hv/n:.0%}   RRF {hf}/{n}={hf/n:.0%}   召回+rerank {hr}/{n}={hr/n:.0%}", flush=True)

run(HARD, "换说法题（难）")
run(EASY, "原题（易）")
