# -*- coding: utf-8 -*-
"""同一个意思，换几种说法，看 TF-IDF 的分数怎么跳"""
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
GOLD = 9
QS = ["你们几点下班", "客服几点上班", "客服营业时间", "你们几点关门", "客服工作到几点", "晚上有人吗"]


def grams(t, n):
    t = t.replace(" ", "")
    return Counter(t[i:i + n] for i in range(max(1, len(t) - n + 1)))


def feats(t):
    f = Counter(); f.update(grams(t, 1)); f.update(grams(t, 2)); return f


def norm(V):
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


df = Counter()
for d in DOCS:
    df.update(set(feats(d)))
idf = {g: np.log((1 + len(DOCS)) / (1 + v)) + 1 for g, v in df.items()}
vocab = {g: i for i, g in enumerate(idf)}


def vec(t):
    v = np.zeros(len(vocab), dtype="float32")
    for g, n in feats(t).items():
        if g in vocab:
            v[vocab[g]] = n * idf[g]
    return v


V = norm(np.array([vec(d) for d in DOCS]))

print(f"{'问法':<12}{'第1名':<8}{'分数':<8}{'正确段排第几'}")
print("-" * 46)
for q in QS:
    sims = V @ norm(np.array([vec(q)]))[0]
    order = np.argsort(-sims)
    top = int(order[0])
    rank = list(order).index(GOLD) + 1
    print(f"{q:<12}{DOCS[top][:5]:<8}{sims[top]:<8.3f}{rank if sims[GOLD] > 0 else '未命中(0分)'}")

print("\n关键：看这些问法里哪个字和资料重合")
for q in QS:
    shared = [g for g in feats(q) if g in vocab and len(g) == 2 and feats(DOCS[GOLD])[g] > 0]
    print(f"  {q:<12} 与客服段时间共有的词：{shared if shared else '一个都没有'}")
