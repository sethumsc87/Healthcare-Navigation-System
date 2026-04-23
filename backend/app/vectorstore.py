import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "app" / "data"
DOCS_DIR = ROOT / "app" / "docs"
CHROMA_DIR = ROOT / ".chroma"
LOCAL_INDEX_PATH = ROOT / ".local_index.json"
COLLECTION_NAME = "policy_docs"


def _embed_text(text: str, dim: int = 192) -> List[float]:
    vec = [0.0] * dim
    tokens = [t.strip(".,:;!?()[]{}\"'").lower() for t in text.split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return vec

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str


def _chunk_text(text: str, source: str, max_chars: int = 700) -> List[Chunk]:
    raw_parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[Chunk] = []
    buf = ""
    chunk_index = 0

    for part in raw_parts:
        candidate = f"{buf}\n\n{part}".strip() if buf else part
        if len(candidate) <= max_chars:
            buf = candidate
            continue

        if buf:
            chunks.append(
                Chunk(
                    chunk_id=f"{source}::chunk-{chunk_index}",
                    text=buf,
                    source=source,
                )
            )
            chunk_index += 1
            buf = ""

        while len(part) > max_chars:
            segment = part[:max_chars]
            chunks.append(
                Chunk(
                    chunk_id=f"{source}::chunk-{chunk_index}",
                    text=segment,
                    source=source,
                )
            )
            chunk_index += 1
            part = part[max_chars:]
        buf = part.strip()

    if buf:
        chunks.append(
            Chunk(
                chunk_id=f"{source}::chunk-{chunk_index}",
                text=buf,
                source=source,
            )
        )
    return chunks


class LocalFallbackIndex:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self.rows = {}
            return
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.rows = payload.get("rows", {})

    def _save(self) -> None:
        self.path.write_text(
            json.dumps({"rows": self.rows}, ensure_ascii=True),
            encoding="utf-8",
        )

    def clear(self) -> None:
        self.rows = {}
        self._save()

    def upsert(self, row_id: str, text: str, source: str) -> None:
        self.rows[row_id] = {
            "text": text,
            "source": source,
            "embedding": _embed_text(text),
        }

    def count(self) -> int:
        return len(self.rows)

    def search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        q = _embed_text(query)
        scored: List[Tuple[float, str, Dict[str, Any]]] = []
        for row_id, row in self.rows.items():
            score = _cosine(q, row.get("embedding", []))
            scored.append((score, row_id, row))
        scored.sort(key=lambda x: x[0], reverse=True)

        out: List[Dict[str, Any]] = []
        for score, row_id, row in scored[:top_k]:
            out.append(
                {
                    "chunk_id": row_id,
                    "content": row.get("text", ""),
                    "source": row.get("source", "unknown"),
                    "score": round(max(0.0, float(score)), 6),
                }
            )
        return out

    def persist(self) -> None:
        self._save()


class VectorStore:
    def __init__(self) -> None:
        self.backend = "local_fallback"
        self._chroma_client = None
        self._chroma_collection = None
        self._embedding_fn = None
        self._local = LocalFallbackIndex(LOCAL_INDEX_PATH)

        try:
            import chromadb
            from chromadb.api.types import EmbeddingFunction

            class HashEmbeddingFunction(EmbeddingFunction):
                def __call__(self, input: List[str]) -> List[List[float]]:
                    return [_embed_text(text) for text in input]

            self._embedding_fn = HashEmbeddingFunction()
            self._chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            self._chroma_collection = self._chroma_client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=self._embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
            self.backend = "chroma"
        except Exception:
            self.backend = "local_fallback"

    def reset_collection(self) -> None:
        if self.backend == "chroma":
            try:
                self._chroma_client.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
            self._chroma_collection = self._chroma_client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=self._embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
            return

        self._local.clear()

    def ingest_docs(self, rebuild: bool = False) -> Dict[str, Any]:
        if rebuild:
            self.reset_collection()

        txt_files = sorted(DOCS_DIR.glob("*.txt"))
        ids: List[str] = []
        docs: List[str] = []
        metadatas: List[Dict[str, str]] = []

        for file_path in txt_files:
            text = file_path.read_text(encoding="utf-8")
            source = file_path.name
            for chunk in _chunk_text(text, source=source):
                ids.append(chunk.chunk_id)
                docs.append(chunk.text)
                metadatas.append({"source": chunk.source})

        if self.backend == "chroma":
            if ids:
                existing_ids = set()
                try:
                    existing = self._chroma_collection.get(ids=ids)
                    existing_ids = set(existing.get("ids") or [])
                except Exception:
                    existing_ids = set()

                new_rows = [
                    (cid, doc, meta)
                    for cid, doc, meta in zip(ids, docs, metadatas)
                    if cid not in existing_ids
                ]
                if new_rows:
                    self._chroma_collection.add(
                        ids=[row[0] for row in new_rows],
                        documents=[row[1] for row in new_rows],
                        metadatas=[row[2] for row in new_rows],
                    )
            count = self._chroma_collection.count()
        else:
            for cid, doc, meta in zip(ids, docs, metadatas):
                self._local.upsert(cid, doc, meta.get("source", "unknown"))
            self._local.persist()
            count = self._local.count()

        return {"documents_indexed": count, "files_seen": len(txt_files), "vector_backend": self.backend}

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.backend == "chroma":
            result = self._chroma_collection.query(
                query_texts=[query],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
            ids = result.get("ids", [[]])[0]
            docs = result.get("documents", [[]])[0]
            metas = result.get("metadatas", [[]])[0]
            distances = result.get("distances", [[]])[0]

            rows: List[Dict[str, Any]] = []
            for cid, doc, meta, dist in zip(ids, docs, metas, distances):
                score = float(max(0.0, 1.0 - float(dist)))
                rows.append(
                    {
                        "chunk_id": cid,
                        "content": doc,
                        "source": (meta or {}).get("source", "unknown"),
                        "score": score,
                    }
                )
            return rows

        return self._local.search(query=query, top_k=top_k)


def load_providers() -> List[Dict[str, str]]:
    csv_path = DATA_DIR / "providers.csv"
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def find_provider(provider_id: str) -> Dict[str, str]:
    providers = load_providers()
    for provider in providers:
        if provider.get("provider_id") == provider_id:
            return provider
    raise ValueError(f"Provider '{provider_id}' not found")
