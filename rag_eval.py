# -*- coding: utf-8 -*-
"""
检索评测：10 段资料 + 10 个问题（每个都标了正确答案），
跑一遍算 Hit@1 / Hit@3，再把错的那几条列出来。

不联网、不花钱。改 DOCS 和 QA 就能评自己的资料。
"""
import numpy as np
from collections import Counter

DOCS = [
    "退货政策：签收后 7 天内可无理由退货，商品需吊牌完整、未使用。退货运费由买家承担，质量问题由卖家承担。",
    "发货时效：现货订单 48 小时内发出，预售款按商品页标注时间发货，节假日顺延。",
    "物流跟踪：订单发货后可在“我的订单”查看物流单号，48 小时无更新请联系客服核实。",
    "退款到账：退款审核通过后原路退回，微信、支付宝 1-3 个工作日到账，银行卡 3-7 个工作日。",
    "发票说明：支持开具电子普通发票，下单时在备注填写公司名称与税号，发货后 3 个工作日内发送到预留邮箱。",
    "售后维修：保修期内非人为损坏免费维修，人为损坏收取材料费。寄回前请先联系客服登记。",
    "会员权益：会员享 95 折、优先发货、专属客服，年费 99 元，可在“我的-会员中心”开通。",
    "优惠券使用：满 199 减 30，不可与会员折扣叠加，下单时在结算页选择，过期不补。",
    "支付方式：支持微信、支付宝、银行卡、花呗分期，暂不支持货到付款。",
    "客服时间：人工客服每日 9:00-22:00 在线，其他时间可留言，次日回复。",
]

# (问题, 正确答案在 DOCS 里的下标)
QA = [
    ("买的衣服不想要了能退吗", 0),
    ("付款后多久能发货", 1),
    ("快递三天没动静了怎么办", 2),
    ("退款什么时候能到账", 3),
    ("能开公司抬头的发票吗", 4),
    ("东西坏了保修吗", 5),
    ("会员多少钱一年", 6),
    ("满减券怎么用", 7),
    ("可以用花呗吗", 8),
    ("客服几点上班", 9),
]

K = 3


def grams(t, n):
    t = t.replace(" ", "")
    return Counter(t[i:i + n] for i in range(max(1, len(t) - n + 1)))


def feats(t):
    f = Counter()
    f.update(grams(t, 1))
    f.update(grams(t, 2))
    return f


def norm(V):
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


def build(docs):
    corpus = docs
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

    return vec, norm(np.array([vec(d) for d in docs]))


def search(vec, V, q, k):
    qv = norm(np.array([vec(q)]))
    sims = V @ qv[0]
    order = np.argsort(-sims)[:k]
    return [(int(i), float(sims[i])) for i in order]


vec, V = build(DOCS)

hit1 = hit3 = 0
fails = []
print(f"{'问题':<14}{'期望':<6}{'命中':<6}{'相似度':<8}结果")
print("-" * 62)
for q, gold in QA:
    res = search(vec, V, q, K)
    top = res[0][0]
    ok1 = top == gold
    in3 = any(i == gold for i, _ in res)
    hit1 += ok1
    hit3 += in3
    if not ok1:
        fails.append((q, gold, res))
    mark = "OK" if ok1 else ("第%d命中" % ([i for i, _ in res].index(gold) + 1) if in3 else "全错")
    print(f"{q:<14}{gold:<6}{top:<6}{res[0][1]:<8.3f}{mark}")

n = len(QA)
print("-" * 62)
print(f"Hit@1 = {hit1}/{n} = {hit1 / n:.0%}    Hit@3 = {hit3}/{n} = {hit3 / n:.0%}")

if fails:
    print("\n错的这几条，看看检索器被什么骗了：")
    for q, gold, res in fails:
        print(f"\n问：{q}")
        print(f"  该中：{DOCS[gold][:32]}…")
        for i, s in res:
            print(f"  实际：{s:.3f}  {DOCS[i][:32]}…")
