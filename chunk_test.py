# -*- coding: utf-8 -*-
"""
切块实验：同一份 1500 字的客服手册，剪成 150 / 300 / 600 字的小块，
看检索命中率怎么变。切太细丢上下文，切太粗检索不准——这中间有个数。

不联网、不花钱。
"""
import numpy as np
from collections import Counter

SECTIONS = [
    "退货政策：签收后 7 天内可无理由退货，商品需吊牌完整、未使用。退货运费由买家承担，质量问题由卖家承担。定制类商品不支持无理由退货。",
    "发货时效：现货订单 48 小时内发出，预售款按商品页标注时间发货，节假日顺延。偏远地区可能额外增加 1-2 天。",
    "物流跟踪：订单发货后可在“我的订单”查看物流单号，48 小时无更新请联系客服核实。快递丢件由平台先行赔付。",
    "退款到账：退款审核通过后原路退回，微信、支付宝 1-3 个工作日到账，银行卡 3-7 个工作日。超时未到账请提供订单号。",
    "发票说明：支持开具电子普通发票，下单时在备注填写公司名称与税号，发货后 3 个工作日内发送到预留邮箱。暂不支持纸质专票。",
    "售后维修：保修期内非人为损坏免费维修，人为损坏收取材料费。寄回前请先联系客服登记，未登记的快件可能被拒收。",
    "会员权益：会员享 95 折、优先发货、专属客服，年费 99 元，可在“我的-会员中心”开通。会员折扣不与优惠券叠加。",
    "优惠券使用：满 199 减 30，不可与会员折扣叠加，下单时在结算页选择，过期不补。同一订单限用一张。",
    "支付方式：支持微信、支付宝、银行卡、花呗分期，暂不支持货到付款。分期手续费由合作机构收取。",
    "客服时间：人工客服每日 9:00-22:00 在线，其他时间可留言，次日回复。紧急问题可在订单页发起工单。",
    "价格保护：商品签收后 15 天内，若同店铺同款降价，可申请补差价，需提供降价截图，每个订单限一次。",
    "门店自提：下单时选择门店自提，备货完成后会短信通知，凭订单号和手机号到店领取，超 7 天未取自动退回并退款。",
    "企业采购：单笔满 5000 元可申请企业账号，支持对公转账与月结，需提交营业执照，审核 2 个工作日。",
    "以旧换新：旧机需能开机且能正常充电，按检测结果估价，抵扣金额在下单时直接减免，最高抵 300 元。",
    "隐私说明：仅收集下单与配送必需的信息，手机号与地址不会提供给第三方，可在“我的-隐私设置”申请删除账号。",
]

QUESTIONS = [
    ("买的衣服不想要了能退吗", 0),
    ("付款后多久能发货", 1),
    ("快递三天没动静了怎么办", 2),
    ("退款什么时候能到账", 3),
    ("会员多少钱一年", 6),
    ("降价了能补差价吗", 10),
    ("可以自己去店里拿吗", 11),
    ("公司采购能开企业账号吗", 12),
]

FULL = ""
SEC_OF = []
for i, s in enumerate(SECTIONS):
    FULL += s + "\n\n"
    SEC_OF += [i] * (len(s) + 2)


def chunk(text, size, overlap):
    out, i = [], 0
    while i < len(text):
        out.append((text[i:i + size], i))
        if i + size >= len(text):
            break
        i += max(1, size - overlap)
    return out


def grams(t, n):
    t = t.replace(" ", "").replace("\n", "")
    return Counter(t[i:i + n] for i in range(max(1, len(t) - n + 1)))


def feats(t):
    f = Counter(); f.update(grams(t, 1)); f.update(grams(t, 2)); return f


def norm(V):
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


def run(size, overlap):
    chunks = chunk(FULL, size, overlap)
    texts = [c for c, _ in chunks]
    gold = [SEC_OF[min(len(FULL) - 1, pos + len(c) // 2)] for c, pos in chunks]

    df = Counter()
    for t in texts:
        df.update(set(feats(t)))
    idf = {g: np.log((1 + len(texts)) / (1 + v)) + 1 for g, v in df.items()}
    vocab = {g: i for i, g in enumerate(idf)}

    def vec(t):
        v = np.zeros(len(vocab), dtype="float32")
        for g, n in feats(t).items():
            if g in vocab:
                v[vocab[g]] = n * idf[g]
        return v

    V = norm(np.array([vec(t) for t in texts]))
    hit1 = hit3 = 0
    misses = []
    for q, want in QUESTIONS:
        sims = V @ norm(np.array([vec(q)]))[0]
        order = np.argsort(-sims)[:3]
        if gold[order[0]] == want:
            hit1 += 1
        else:
            misses.append((q, want, gold[order[0]]))
        if want in [gold[i] for i in order]:
            hit3 += 1
    n = len(QUESTIONS)
    return len(texts), hit1 / n, hit3 / n, misses


print(f"全文 {len(FULL)} 字，{len(SECTIONS)} 个小节，{len(QUESTIONS)} 道题\n")
print(f"{'块大小':<8}{'块数':<6}{'Hit@1':<8}{'Hit@3':<8}")
print("-" * 34)
for size in (150, 300, 600):
    cnt, h1, h3, _ = run(size, size // 4)
    print(f"{size:<8}{cnt:<6}{h1:<8.0%}{h3:<8.0%}")

def run_by_section():
    texts, gold = SECTIONS, list(range(len(SECTIONS)))
    df = Counter()
    for t in texts:
        df.update(set(feats(t)))
    idf = {g: np.log((1 + len(texts)) / (1 + v)) + 1 for g, v in df.items()}
    vocab = {g: i for i, g in enumerate(idf)}

    def vec(t):
        v = np.zeros(len(vocab), dtype="float32")
        for g, n in feats(t).items():
            if g in vocab:
                v[vocab[g]] = n * idf[g]
        return v

    V = norm(np.array([vec(t) for t in texts]))
    hit1 = 0
    misses = []
    for q, want in QUESTIONS:
        sims = V @ norm(np.array([vec(q)]))[0]
        top = int(np.argsort(-sims)[0])
        if gold[top] == want:
            hit1 += 1
        else:
            misses.append((q, want, gold[top]))
    return len(texts), hit1 / len(QUESTIONS), misses


cnt, h1, miss = run_by_section()
print(f"\n改成「一个小节一块」（{cnt} 块）：Hit@1 = {h1:.0%}")
for q, want, got in miss:
    print(f"  还是错：问「{q}」该中 {SECTIONS[want][:8]}…，实际中 {SECTIONS[got][:8]}…")

print("\n300 字一块，里面装了哪几节（越混越不准）：")
for k, (c, pos) in enumerate(chunk(FULL, 300, 75)):
    ids = sorted(set(SEC_OF[pos:min(len(FULL), pos + len(c))]))
    print(f"  块{k+1}：{len(c)} 字，装了下标 {ids} 这几节")

print("\n300 字块错在哪：")
for q, want, got in run(300, 75)[3]:
    print(f"  问「{q}」该中第 {want} 节（{SECTIONS[want][:8]}…），实际中第 {got} 节（{SECTIONS[got][:8]}…）")
