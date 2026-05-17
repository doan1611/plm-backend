from pathlib import Path
from typing import Dict, List, Optional

from app.models.search import SearchDocument, SearchResult
from app.services.retrieval_service import RetrievalService


class SearchEngine:
    def __init__(
        self,
        persist_directory: str = "data/chroma",
        collection_name: str = "plm_issues",
        ollama_url: str = "http://127.0.0.1:11434",
        embed_model: str = "nomic-embed-text",
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.retriever = RetrievalService(
            persist_directory=str(self.persist_directory),
            collection_name=collection_name,
            ollama_url=ollama_url,
            embed_model=embed_model,
        )

    def ingest(self, documents: List[SearchDocument]) -> None:
        self.retriever.index(documents)

    def search(
        self,
        query: str,
        top_k: int = 5,
        use_rerank: bool = False,
        metadata_filter: Optional[Dict[str, any]] = None,
    ) -> List[SearchResult]:
        return self.retriever.search(
            query=query,
            top_k=top_k,
            use_rerank=use_rerank,
            metadata_filter=metadata_filter,
        )


if __name__ == "__main__":
    sample_documents = [
        SearchDocument(
            id="issue_1",
            document="Bluetooth reconnect timeout. HCI_ERR_CONN_TIMEOUT ACL disconnected",
            metadata={"module": "bluetooth"},
        ),
        SearchDocument(
            id="issue_2",
            document="Login fails during password reset. Server error 503.",
            metadata={"module": "auth"},
        ),
        SearchDocument(
            id="issue_3",
            document="UI freezes on report generation after long query.",
            metadata={"module": "ui"},
        ),
    ]

    engine = SearchEngine()
    engine.ingest(sample_documents)

    query = "bluetooth connection timeout"
    results = engine.search(query, top_k=3, use_rerank=False)

    print(f"Query: {query}\n")
    for result in results:
        print(f"id={result.id}")
        print(f"final_score={result.final_score:.4f} semantic_score={result.semantic_score:.4f} keyword_score={result.keyword_score:.4f}")
        print(f"metadata={result.metadata}")
        print(f"document={result.document}\n")
