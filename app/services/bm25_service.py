from typing import Any, Dict, List, Optional

try:
    from bm25s import BM25Okapi
except ImportError:
    from bm25s import BM25 as BM25Okapi

from app.models.search import SearchDocument


def simple_tokenize(text: str) -> List[str]:
    return [token for token in text.lower().split() if token]


class BM25Service:
    def __init__(self) -> None:
        self.ids: List[str] = []
        self.documents: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []
        self.bm25: Optional[BM25Okapi] = None

    def index_documents(self, documents: List[SearchDocument]) -> None:
        self.ids = [doc.id for doc in documents]
        self.documents = [doc.document for doc in documents]
        self.metadatas = [doc.metadata for doc in documents]
        corpus = [simple_tokenize(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.bm25 is None:
            return []

        query_tokens = simple_tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        ranked = sorted(
            [(index, float(score)) for index, score in enumerate(scores)],
            key=lambda item: item[1],
            reverse=True,
        )

        hits: List[Dict[str, Any]] = []
        for index, score in ranked[:top_k]:
            hits.append(
                {
                    "id": self.ids[index],
                    "document": self.documents[index],
                    "metadata": self.metadatas[index],
                    "keyword_score": float(score),
                }
            )

        return hits
