# Annual report hybrid retrieval

Page-aware PDF extraction, local MiniLM embeddings, Chroma semantic retrieval, BM25 keyword retrieval, reciprocal rank fusion and optional cross encoder reranking. No answer generation is included.

**Current status:** Prototype. The Chroma persistence test caused a native access violation on the original Windows environment, even though indexing and searching the three reports worked there. Retrieval quality and the complete test suite require further validation.

```mermaid
flowchart TD
    UI[Streamlit Dashboard] --> Q[User Question]
    Q --> Cache{Semantic Cache - Redis}
    Cache -->|Data Present| UI
    Cache -->|Data Absent| Emb[Embedding Model: all-MiniLM-L6-v2]
    Emb --> QEmb[Question Embedding]
    QEmb --> Chroma[ChromaDB Semantic Search]
    Q --> BM25[BM25 Keyword Search]
    Chroma --> RRF[RRF]
    BM25 --> RRF
    RRF --> Rerank[Cross-Encoder Reranking]
    Rerank --> LLM[LLM Answer Generation]
    LLM -->|No / Insufficient| NotFound[Not Found]
    LLM -->|Yes| Cite[Citation Validation: Page, Company, Year]
    Cite -->|Invalid| NotFound
    Cite -->|Valid| Store[Store Result in Cache]
    Store --> UI
    NotFound --> UI
```

## Setup

Python 3.10+ recommended. Create and activate a virtual environment, then run `pip install -r requirements.txt`. The first model load downloads `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions); subsequent loads use the local model cache. No paid API or API key is required.

Place PDFs in `data/pdfs/`. Copy `manifest.example.json` to a local manifest and provide the actual filename, company, report name, and fiscal year for each PDF. Use a distinct report name or year for separate reports. PDF page numbers are one-based; section name is empty when not known.

```powershell
python main.py ingest --manifest manifest.json
python main.py search "employee attrition rate" --top-k 10
python main.py search "employee attrition rate" --top-k 10 --rerank --rerank-candidates 30
python main.py search "revenue" --company "Infosys" --year "2025-26"
python main.py ask "What was the employee attrition rate?" --company "Infosys" --year "2025-26"
streamlit run app.py
python -m pytest -q
```

Extraction preserves pages, handles blank pages and logs page failures. Chunk sizes (700 words, 120 overlap) approximate tokens, preserving paragraph boundaries when practical. Page text is cleaned conservatively; repeated headers are retained to avoid deleting financial content. Validate extraction visually for multi-column and table pages.

Chroma persists locally under `storage/chroma_db`. Existing chunk IDs are skipped to avoid generating embeddings again. The manifest is authoritative: rerunning ingestion removes records absent from it. Rebuild the database when changing the embedding model. `data/processed/chunks.json` is the source for an in-memory BM25 index, built once per retriever instance, not per query. Both generated locations and PDFs are ignored by Git.

BM25 tokenizes words and numeric terms with `rank-bm25`. Semantic search uses normalized MiniLM embeddings and cosine distance. RRF combines one-based ranks using `sum(1/(60+rank))`; it never adds incomparable BM25 scores and vector distances.

The optional reranker uses `cross-encoder/ms-marco-MiniLM-L-6-v2` from Sentence Transformers and loads it once per process. It uses `storage/cross_encoder_model` when present; otherwise the first use downloads model weights. Set `CROSS_ENCODER_MODEL` to override this choice with a model name or local folder. It scores query and chunk pairs, reranks the top 30 RRF candidates by default and retains the original metadata. The model truncates pairs beyond 512 model tokens, so evidence near the end of long chunks may be missed. Scores are model logits used for ordering, not calibrated probabilities or evidence sufficiency checks.

## Integration contract

```python
from qa.pipeline import hybrid_retrieve
results = hybrid_retrieve("What was employee attrition?", top_k=10,
                          company_name="Infosys", fiscal_year="2025-26")
# Pass [(query, result["text"]) for result in results] to a cross-encoder.
```

To include the cross encoder, use `from qa.pipeline import reranked_retrieve` and call `reranked_retrieve(query, top_k=10, rerank_candidates=30)`. It returns the same fields plus `rrf_rank` and `cross_encoder_score`. `rerank_candidates` must be at least `top_k`. The original `hybrid_retrieve` remains available for RRF-only retrieval.

Each result is a dict containing `chunk_id`, `text`, `company_name`, `report_name`, `fiscal_year`, one-based `page_number`, `section_name` (empty when unknown), `bm25_score`, `semantic_score` (cosine similarity), `semantic_distance` (cosine distance), and `rrf_score`. A missing score is `None` when a chunk only appeared in the other search. Scores are ranking signals, not probabilities. `candidate_k` and `rrf_k` are optional arguments. Do not treat retrieved chunks as verified answers.

Tests use synthetic data and a deterministic test embedding, and need no model download or API key. The real MiniLM model requires a separate integration check after it is available locally.
