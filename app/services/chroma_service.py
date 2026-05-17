from typing import Any, Dict, List

import chromadb
from chromadb.utils import embedding_functions

from app.models.search import SearchDocument


class ChromaService:
    def __init__(
        self,
        persist_directory: str,
        collection_name: str = "plm_issues",
        ollama_url: str = "http://127.0.0.1:11434",
        model_name: str = "nomic-embed-text",
    ) -> None:
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.embedding_function = embedding_functions.OllamaEmbeddingFunction(
            model_name=model_name,
            base_url=ollama_url,
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
        )

    def upsert_documents(self, documents: List[SearchDocument]) -> None:
        ids = [doc.id for doc in documents]
        texts = [doc.document for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
        )

    def semantic_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        result = self.collection.query(query_texts=[query], n_results=top_k)
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        hits = []
        for doc_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            score = 0.0
            if distance is not None:
                try:
                    score = 1.0 / (1.0 + float(distance))
                except (ValueError, TypeError):
                    score = 0.0
            hits.append(
                {
                    "id": doc_id,
                    "document": text,
                    "metadata": metadata,
                    "semantic_score": float(score),
                }
            )

        return hits
