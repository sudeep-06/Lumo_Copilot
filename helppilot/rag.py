"""RAG: Chroma vector store + cross-encoder reranker with zero-dependency fallback.

If `chromadb` and `sentence-transformers` are installed and reachable, Lumo uses
semantic recall + cross-encoder reranking. In lightweight cloud environments (or
when offline), it automatically falls back to a fast, deterministic BM25-style
keyword scorer over KB_DOCS so retrieval never crashes.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from . import config
from .kb_docs import KB_DOCS

_client = None
_collection = None
_reranker = None
_embed_fn = None

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "for",
    "from", "get", "has", "have", "how", "i", "if", "in", "is", "it", "me", "my",
    "no", "not", "of", "on", "or", "our", "so", "that", "the", "this", "to", "up",
    "was", "we", "what", "when", "where", "which", "who", "will", "with", "you", "your",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in _STOPWORDS]


def _chunk(text: str, max_chars: int = 350) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    buf = ""
    for s in sentences:
        if buf and len(buf) + len(s) + 1 > max_chars:
            chunks.append(buf.strip())
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        chunks.append(buf.strip())
    return chunks


def _bm25_fallback(query: str, k: int = 3) -> list[dict]:
    """Zero-dependency BM25-like lexical retriever over KB_DOCS chunks."""
    q_tokens = _tokenize(query)
    if not q_tokens:
        return []

    corpus: list[tuple[str, str, str, list[str]]] = []
    for doc in KB_DOCS:
        for ch in _chunk(doc["text"]):
            corpus.append((doc["id"], doc["title"], ch, _tokenize(f"{doc['title']} {ch}")))

    n_docs = len(corpus)
    avg_len = sum(len(toks) for _, _, _, toks in corpus) / max(n_docs, 1)
    df: Counter[str] = Counter()
    for _, _, _, toks in corpus:
        for term in set(toks):
            df[term] += 1

    k1, b = 1.5, 0.75
    scored: list[tuple[float, str, str, str]] = []
    for doc_id, title, text, toks in corpus:
        if not toks:
            continue
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for term in q_tokens:
            if term not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            freq = tf[term]
            score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / avg_len))
        if score > 0:
            scored.append((score, doc_id, title, text))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {"doc_id": doc_id, "title": title, "text": text, "score": round(score, 4)}
        for score, doc_id, title, text in scored[:k]
    ]


def _get_embed_fn():
    global _embed_fn
    if _embed_fn is None:
        from chromadb.utils import embedding_functions

        _embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.EMBEDDING_MODEL
        )
    return _embed_fn


def _get_client():
    global _client
    if _client is None:
        import chromadb

        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _client


def _get_collection():
    global _collection
    if _collection is None:
        _collection = _get_client().get_or_create_collection(
            name=config.CHROMA_COLLECTION,
            embedding_function=_get_embed_fn(),
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(config.RERANK_MODEL)
    return _reranker


def is_chroma_available() -> bool:
    try:
        import chromadb  # noqa: F401
        import sentence_transformers  # noqa: F401

        return True
    except Exception:
        return False


def build_index() -> int:
    """Drop and rebuild the Chroma collection from KB_DOCS. Returns chunk count."""
    if not is_chroma_available():
        return sum(len(_chunk(d["text"])) for d in KB_DOCS)
    client = _get_client()
    try:
        client.delete_collection(config.CHROMA_COLLECTION)
    except Exception:
        pass
    global _collection
    _collection = None
    col = _get_collection()

    ids, docs, metas = [], [], []
    for doc in KB_DOCS:
        for i, chunk in enumerate(_chunk(doc["text"])):
            ids.append(f'{doc["id"]}::{i}')
            docs.append(chunk)
            metas.append({"doc_id": doc["id"], "title": doc["title"], "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return len(ids)


def retrieve(query: str, k: int = 3, fetch_k: int = 8) -> list[dict]:
    """Return top-k policy passages for `query`, using Chroma when available else BM25."""
    if not is_chroma_available():
        return _bm25_fallback(query, k=k)
    try:
        col = _get_collection()
        if col.count() == 0:
            build_index()
        res = col.query(query_texts=[query], n_results=fetch_k)
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        if not docs:
            return _bm25_fallback(query, k=k)

        scores = _get_reranker().predict([(query, d) for d in docs])
        ranked = sorted(zip(scores, docs, metas), key=lambda x: float(x[0]), reverse=True)[:k]
        return [
            {
                "doc_id": m["doc_id"],
                "title": m["title"],
                "text": d,
                "score": round(float(s), 4),
            }
            for s, d, m in ranked
        ]
    except Exception:
        return _bm25_fallback(query, k=k)


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "my package never arrived, can I get a refund?"
    print(f"Query: {q}\n")
    for r in retrieve(q):
        print(f"[{r['doc_id']}] ({r['score']})  {r['title']}")
        print(f"    {r['text'][:160]}...\n")
