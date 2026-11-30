import re
from rank_bm25 import BM25Okapi

def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower())

class BM25Retriever:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        corpus = [tokenize(c["text"]) for c in self.chunks]
        self.index = BM25Okapi(corpus) if corpus and any(corpus) else None

    def search(self, query, top_k=10, company_name=None, fiscal_year=None):
        if top_k <= 0: raise ValueError("top_k must be positive")
        tokens = tokenize(query)
        if not tokens or self.index is None: return []
        scores = self.index.get_scores(tokens)
        matches = [dict(c, bm25_score=float(score)) for c,score in zip(self.chunks, scores)
                   if score > 0 and (not company_name or c["company_name"] == company_name)
                   and (not fiscal_year or c["fiscal_year"] == fiscal_year)]
        return sorted(matches, key=lambda x: (-x["bm25_score"], x["chunk_id"]))[:top_k]

def reciprocal_rank_fusion(lists, k=60, top_k=10):
    if k < 0 or top_k <= 0: raise ValueError("Invalid RRF parameters")
    merged = {}
    for results in lists:
        seen = set()
        for rank, item in enumerate(results, 1):
            ident = item["chunk_id"]
            if ident in seen: continue
            seen.add(ident)
            if ident not in merged:
                merged[ident] = {**item, "bm25_score": None, "semantic_score": None, "semantic_distance": None, "rrf_score": 0.0}
            for key in ("bm25_score", "semantic_score", "semantic_distance"):
                if item.get(key) is not None: merged[ident][key] = item[key]
            merged[ident]["rrf_score"] += 1.0 / (k + rank)
    return sorted(merged.values(), key=lambda x: (-x["rrf_score"], x["chunk_id"]))[:top_k]

class HybridRetriever:
    def __init__(self, chunks, store):
        self.bm25 = BM25Retriever(chunks)
        self.store = store

    def hybrid_retrieve(self, query, top_k=10, candidate_k=None, company_name=None, fiscal_year=None, rrf_k=60):
        if not query.strip(): raise ValueError("query cannot be empty")
        n = candidate_k or max(top_k, 20)
        kw = dict(top_k=n, company_name=company_name, fiscal_year=fiscal_year)
        return reciprocal_rank_fusion([self.bm25.search(query, **kw), self.store.search(query, **kw)], k=rrf_k, top_k=top_k)
