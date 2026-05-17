from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class SearchDocument:
    id: str
    document: str
    metadata: Dict[str, Any]


@dataclass
class SearchResult:
    id: str
    document: str
    metadata: Dict[str, Any]
    semantic_score: float
    keyword_score: float
    final_score: float
    rerank_score: Optional[float] = None
