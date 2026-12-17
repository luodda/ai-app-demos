import os
# -*- coding: utf-8 -*-
# 装完 faiss 之后，先跑这一个文件，把两件事验掉再往下写。
# 把下面 KEY / URL 换成 text.py 里那两行（别发给我）

KEY = os.environ["OPENAI_API_KEY"]
URL = "https://www.viseapi.com/v1"

print("=" * 40)
print("1) faiss 装上了吗")
try:
    import faiss
    import numpy
    print("   faiss OK  版本", faiss.__version__, " numpy", numpy.__version__)
except Exception as e:
    print("   faiss 失败：", type(e).__name__, e)

print("2) 中转站支持 embeddings 吗")
from openai import OpenAI

c = OpenAI(api_key=KEY, base_url=URL)

for model in ["text-embedding-3-small", "text-embedding-3-large", "bge-m3"]:
    try:
        r = c.embeddings.create(model=model, input=["今天天气不错"])
        vec = r.data[0].embedding
        print(f"   {model} 可用，向量维度 = {len(vec)}")
        break
    except Exception as e:
        print(f"   {model} 不行：", type(e).__name__, str(e)[:120])
print("=" * 40)
