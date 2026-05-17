from typing import Any, Dict, Iterable, List, Optional

from app.models.search import SearchDocument, SearchResult
from app.services.bm25_service import BM25Service
from app.services.chroma_service import ChromaService
from app.services.rerank_service import RerankService


class RetrievalService:
    def __init__(
        self,
        persist_directory: str,
        collection_name: str = "plm_issues",
        ollama_url: str = "http://127.0.0.1:11434",
        embed_model: str = "nomic-embed-text",
    ) -> None:
        self.chroma_service = ChromaService(
            persist_directory=persist_directory,
            collection_name=collection_name,
            ollama_url=ollama_url,
            model_name=embed_model,
        )
        self.bm25_service = BM25Service()
        self.rerank_service: Optional[RerankService] = None

    def index(self, documents: List[SearchDocument]) -> None:
        self.chroma_service.upsert_documents(documents)
        self.bm25_service.index_documents(documents)

    @staticmethod
    def _matches_filter(metadata: Dict[str, Any], metadata_filter: Optional[Dict[str, Any]]) -> bool:
        if not metadata_filter:
            return True
        return all(metadata.get(key) == value for key, value in metadata_filter.items())

    def _merge_hits(
        self,
        semantic_hits: Iterable[Dict[str, Any]],
        keyword_hits: Iterable[Dict[str, Any]],
        metadata_filter: Optional[Dict[str, Any]],
        semantic_weight: float,
        keyword_weight: float,
    ) -> List[Dict[str, Any]]:
        candidates: Dict[str, Dict[str, Any]] = {}

        for hit in semantic_hits:
            if not self._matches_filter(hit["metadata"], metadata_filter):
                continue
            candidates[hit["id"]] = {
                "id": hit["id"],
                "document": hit["document"],
                "metadata": hit["metadata"],
                "semantic_score": hit["semantic_score"],
                "keyword_score": 0.0,
            }

        for hit in keyword_hits:
            if not self._matches_filter(hit["metadata"], metadata_filter):
                continue
            record = candidates.get(hit["id"])
            if record is None:
                candidates[hit["id"]] = {
                    "id": hit["id"],
                    "document": hit["document"],
                    "metadata": hit["metadata"],
                    "semantic_score": 0.0,
                    "keyword_score": hit["keyword_score"],
                }
            else:
                record["keyword_score"] = hit["keyword_score"]

        results = []
        for candidate in candidates.values():
            candidate["final_score"] = (
                candidate["semantic_score"] * semantic_weight
                + candidate["keyword_score"] * keyword_weight
            )
            results.append(candidate)

        return sorted(results, key=lambda item: item["final_score"], reverse=True)

    def _ensure_reranker(self) -> None:
        if self.rerank_service is None:
            self.rerank_service = RerankService()

    def search(
        self,
        query: str,
        top_k: int = 5,
        use_rerank: bool = False,
        metadata_filter: Optional[Dict[str, Any]] = None,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3,
    ) -> List[SearchResult]:
        semantic_hits = self.chroma_service.semantic_search(query, top_k=top_k * 3)
        keyword_hits = self.bm25_service.search(query, top_k=top_k * 3)
        merged = self._merge_hits(
            semantic_hits,
            keyword_hits,
            metadata_filter,
            semantic_weight,
            keyword_weight,
        )[:top_k]

        if use_rerank:
            self._ensure_reranker()
            merged = self.rerank_service.rerank(query, merged)[:top_k]

        return [
            SearchResult(
                id=item["id"],
                document=item["document"],
                metadata=item["metadata"],
                semantic_score=item.get("semantic_score", 0.0),
                keyword_score=item.get("keyword_score", 0.0),
                final_score=item.get("final_score", 0.0),
                rerank_score=item.get("rerank_score"),
            )
            for item in merged
        ]
