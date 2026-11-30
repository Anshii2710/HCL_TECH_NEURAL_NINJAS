import chromadb

class ChromaStore:
    def __init__(self, path, embedder):
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection("annual_reports", metadata={"hnsw:space": "cosine", "hnsw:num_threads": 1})

    def add(self, chunks):
        for i in range(0, len(chunks), 128):
            batch = chunks[i:i+128]
            existing = set(self.collection.get(ids=[c["chunk_id"] for c in batch])["ids"])
            new = [c for c in batch if c["chunk_id"] not in existing]
            if not new: continue
            self.collection.add(ids=[c["chunk_id"] for c in new],
                documents=[c["text"] for c in new],
                metadatas=[{k:v for k,v in c.items() if k not in ("text", "chunk_id")} for c in new],
                embeddings=self.embedder.encode([c["text"] for c in new]))

    def search(self, query, top_k=10, company_name=None, fiscal_year=None):
        if top_k <= 0: raise ValueError("top_k must be positive")
        filters = [{k: v} for k,v in (("company_name", company_name), ("fiscal_year", fiscal_year)) if v]
        where = filters[0] if len(filters) == 1 else {"$and": filters} if filters else None
        if self.collection.count() == 0: return []
        result = self.collection.query(query_embeddings=self.embedder.encode([query]), n_results=min(top_k, self.collection.count()), where=where, include=["documents", "metadatas", "distances"])
        return [dict(chunk_id=i, text=t, **m, semantic_distance=float(d), semantic_score=1-float(d))
                for i,t,m,d in zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0])]
