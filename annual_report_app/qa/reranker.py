"""Cross encoder reranking for the output of reciprocal rank fusion."""

import math
import os
from .config import ROOT

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model_name=None, model=None, batch_size=16):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if model is None:
            from sentence_transformers import CrossEncoder
            local_model = ROOT / "storage" / "cross_encoder_model"
            chosen = model_name or os.environ.get("CROSS_ENCODER_MODEL")
            if not chosen:
                chosen = str(local_model) if local_model.is_dir() else MODEL_NAME
            model = CrossEncoder(chosen, max_length=512)
        self.model = model
        self.batch_size = batch_size

    def rerank(self, query, chunks, top_k=10):
        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not chunks:
            return []
        pairs = [(query, chunk["text"]) for chunk in chunks]
        scores = list(self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False))
        if len(scores) != len(chunks):
            raise ValueError("Cross encoder returned an unexpected number of scores")
        output = []
        for rank, (chunk, score) in enumerate(zip(chunks, scores), 1):
            score = float(score)
            if not math.isfinite(score):
                raise ValueError("Cross encoder returned a non-finite score")
            output.append({**chunk, "rrf_rank": rank, "cross_encoder_score": score})
        return sorted(output, key=lambda item: (-item["cross_encoder_score"], item["rrf_rank"]))[:top_k]
