from rank_bm25 import BM25Okapi
from functools import lru_cache
from app.preprocessing import tokenize_for_search


def dense_search(collection, query_vector: list[float], top_k: int) -> list[dict]:
    count = collection.count()
    if not count:
        return []
    result = collection.query(query_embeddings=[query_vector], n_results=min(top_k, count),
                              include=["documents", "metadatas", "distances"])
    items = []
    for i, text in enumerate(result.get("documents", [[]])[0]):
        meta, distance = result["metadatas"][0][i], result["distances"][0][i]
        items.append({"text": text, "filename": meta["filename"],
                      "page": meta.get("page") or None, "distance": float(distance),
                      "doc_id": meta.get("doc_id"), "chunk_index": meta.get("chunk_index")})
    return items


def hybrid_search(collection, query: str, query_vector: list[float], top_k: int, candidate_k: int = 20) -> list[dict]:
    dense = dense_search(collection, query_vector, candidate_k)
    all_data = collection.get(include=["documents", "metadatas"])
    docs = all_data.get("documents") or []
    metas = all_data.get("metadatas") or []
    if not docs:
        return dense[:top_k]
    corpus = [tokenize_for_search(d) for d in docs]
    query_tokens = tokenize_for_search(query)
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query_tokens)
    lexical_order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:candidate_k]
    lexical = []
    for i in lexical_order:
        m = metas[i]
        lexical.append({"text": docs[i], "filename": m["filename"], "page": m.get("page") or None,
                        "distance": 1.0, "doc_id": m.get("doc_id"), "chunk_index": m.get("chunk_index"),
                        "bm25_score": float(scores[i])})
    # Reciprocal Rank Fusion avoids mixing incomparable dense-distance and BM25 scales.
    fused = {}
    for rank, item in enumerate(dense, 1):
        key = (item.get("doc_id"), item.get("chunk_index"))
        fused[key] = {**item, "rrf": 1 / (60 + rank)}
    for rank, item in enumerate(lexical, 1):
        key = (item.get("doc_id"), item.get("chunk_index"))
        if key in fused:
            fused[key]["rrf"] += 1 / (60 + rank)
        else:
            item["rrf"] = 1 / (60 + rank)
            fused[key] = item
    return sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)[:top_k]


@lru_cache(maxsize=2)
def _load_reranker(model_name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)


def rerank_results(query: str, items: list[dict], model_name: str) -> list[dict]:
    if not items:
        return items
    model = _load_reranker(model_name)
    pairs = [(query, item["text"]) for item in items]
    scores = model.predict(pairs)
    ranked = [{**item, "rerank_score": float(score)} for item, score in zip(items, scores)]
    return sorted(ranked, key=lambda x: x["rerank_score"], reverse=True)
