import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.models.search import SearchDocument
from search_engine import SearchEngine


def load_documents(filename: Path) -> List[SearchDocument]:
    with filename.open("r", encoding="utf-8") as file:
        raw = json.load(file)
    return [SearchDocument(**item) for item in raw]


def sample_documents() -> List[SearchDocument]:
    return [
        SearchDocument(
            id="issue_1",
            document="Bluetooth reconnect timeout. HCI_ERR_CONN_TIMEOUT ACL disconnected",
            metadata={"module": "bluetooth"},
        ),
        SearchDocument(
            id="issue_2",
            document="Camera driver will not initialize after suspend.",
            metadata={"module": "camera"},
        ),
        SearchDocument(
            id="issue_3",
            document="Error saving BOM changes in PLM release workflow.",
            metadata={"module": "plm"},
        ),
    ]


def main() -> None:
    engine = SearchEngine(persist_directory=str(Path(__file__).resolve().parents[1] / "data" / "chroma"))
    source_path = Path("./data/sample_issues.json")
    documents: List[SearchDocument]

    if source_path.exists():
        documents = load_documents(source_path)
    else:
        documents = sample_documents()

    engine.ingest(documents)
    print(f"Indexed {len(documents)} documents to {engine.persist_directory}")


if __name__ == "__main__":
    main()
