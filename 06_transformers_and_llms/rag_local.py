"""本地RAG最小闭环（无需外部向量库，纯numpy实现示意）
目标：
- 理解RAG流程：切分->向量化->检索->拼接prompt
- 该脚本使用“简化embedding”：hash trick（教学用，不追求效果）

运行：
    python 06_transformers_and_llms/rag_local.py
"""
from __future__ import annotations
import re
import numpy as np
from pathlib import Path


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50):
    chunks = []
    i = 0
    while i < len(text):
        chunks.append(text[i:i+chunk_size])
        i += chunk_size - overlap
    return chunks


def simple_embed(text: str, dim: int = 512):
    """简化embedding：把token hash到固定维度并归一化（教学示意）"""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[A-Za-z]+|[\u4e00-\u9fa5]+", text.lower())
    for t in tokens:
        idx = hash(t) % dim
        vec[idx] += 1.0
    norm = np.linalg.norm(vec) + 1e-9
    return vec / norm


def topk_retrieval(query: str, chunks: list[str], k: int = 3):
    q = simple_embed(query)
    embs = np.stack([simple_embed(c) for c in chunks], axis=0)
    scores = embs @ q
    idx = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i]), chunks[i]) for i in idx]


def build_prompt(query: str, retrieved: list[tuple[int, float, str]]):
    ctx = "\n\n".join([f"[chunk {i} score={s:.3f}]\n{c}" for i, s, c in retrieved])
    return f"You are a helpful assistant. Use the context to answer.\n\nContext:\n{ctx}\n\nQuestion: {query}\nAnswer:"


def main():
    # 默认用本教程主文档的一部分做知识库（也可换成你自己的txt/markdown）
    doc = Path("AI_Zero_to_One_Course.md")
    text = doc.read_text(encoding="utf-8")
    chunks = chunk_text(text)

    query = "RAG 的基本流程是什么？"
    retrieved = topk_retrieval(query, chunks, k=3)
    print("retrieved:")
    for i, s, _ in retrieved:
        print(i, s)

    prompt = build_prompt(query, retrieved)
    print("\n--- prompt preview ---\n")
    print(prompt[:1200])


if __name__ == "__main__":
    main()
