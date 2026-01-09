"""构建简易向量索引（教学版，numpy + hash embedding）
运行：
    python 08_projects/project3_rag_qa/build_index.py
"""
from __future__ import annotations
import json
import re
import numpy as np
from pathlib import Path


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80):
    chunks = []
    i = 0
    while i < len(text):
        chunks.append(text[i:i+chunk_size])
        i += chunk_size - overlap
    return chunks


def simple_embed(text: str, dim: int = 512):
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[A-Za-z]+|[\u4e00-\u9fa5]+", text.lower())
    for t in tokens:
        vec[hash(t) % dim] += 1.0
    vec /= (np.linalg.norm(vec) + 1e-9)
    return vec


def main():
    doc = Path("AI_Zero_to_One_Course.md").read_text(encoding="utf-8")
    chunks = chunk_text(doc)
    embs = np.stack([simple_embed(c) for c in chunks], axis=0)

    out_dir = Path("artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "index_embs.npy", embs)
    (out_dir / "index_chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved index to artifacts/")


if __name__ == "__main__":
    main()
