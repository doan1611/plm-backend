# PLM Backend

Lightweight local hybrid search for PLM issues and technical logs.

## Features

- semantic search with ChromaDB + Ollama embeddings
- keyword search with BM25 using `bm25s`
- hybrid score fusion
- optional CrossEncoder reranking
- local persistent Chroma storage

## Installation

1. Create a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Ollama Setup

1. Install Ollama following https://ollama.com/
2. Start the Ollama API server locally:

```bash
ollama serve
```

3. Confirm `nomic-embed-text` is available:

```bash
ollama models
```

The backend defaults to `http://127.0.0.1:11434` for Ollama.

## Ingest Data

Use the sample ingestion script:

```bash
cd plm-backend
python scripts/ingest.py
```

The script will ingest sample issue chunks into `data/chroma`.

To ingest a JSON file, place it in `plm-backend/data/sample_issues.json` with the format:

```json
[
  {
    "id": "issue_1",
    "document": "Bluetooth reconnect timeout. HCI_ERR_CONN_TIMEOUT ACL disconnected",
    "metadata": {"module": "bluetooth"}
  }
]
```

## Search

Use the engine in `plm-backend/search_engine.py`:

```python
from search_engine import SearchEngine

engine = SearchEngine()
results = engine.search("bluetooth connection timeout", top_k=5, use_rerank=False)
for item in results:
    print(item)
```

## Architecture

- `app/services/chroma_service.py` — handles Chroma persistence and semantic retrieval
- `app/services/bm25_service.py` — builds BM25 index and keyword ranking
- `app/services/rerank_service.py` — optional CrossEncoder reranking
- `app/services/retrieval_service.py` — merges semantic and keyword scores into a hybrid ranking
- `search_engine.py` — simple API wrapper for ingestion and search
- `scripts/ingest.py` — example ingestion flow

## Hybrid Scoring

Final score is computed as:

```text
final_score = semantic_score * 0.7 + keyword_score * 0.3
```

Returned results include:

- `semantic_score`
- `keyword_score`
- `final_score`
- `rerank_score` (when enabled)

## Example Output

```text
Query: bluetooth connection timeout
id=issue_1
final_score=0.8234 semantic_score=0.8600 keyword_score=0.4200
metadata={'module': 'bluetooth'}
document=Bluetooth reconnect timeout. HCI_ERR_CONN_TIMEOUT ACL disconnected
```
