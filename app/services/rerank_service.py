from typing import Dict, List

from sentence_transformers import CrossEncoder


class RerankService:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: List[Dict[str, any]]) -> List[Dict[str, any]]:
        pairs = [[query, candidate["document"]] for candidate in candidates]
        scores = self.model.predict(pairs)

        for candidate, score in zip(candidates, scores):
            candidate["rerank_score"] = float(score)

        return sorted(candidates, key=lambda item: item["rerank_score"], reverse=True)
