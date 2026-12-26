"""retrieval/vector_store.py - ChromaDB persistence for the prospectus chunks."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Dict, List, Tuple

import chromadb
from chromadb.config import Settings

from config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL
from ingestion.chunker import Chunk
from retrieval.embedder import embed_texts

logger = logging.getLogger(__name__)
_REBUILD = "Run:  python scripts/build_index.py"


@lru_cache(maxsize=1)
def get_client():
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))


def replace_index(chunks: List[Chunk]) -> int:
    """
    Replace the whole index with `chunks`.

    Everything is embedded and written under a temporary name first, so a crash
    part-way leaves the previous index usable, and re-running never duplicates.
    """
    client = get_client()
    names = {c.name for c in client.list_collections()}
    known: Dict[str, list] = {}         # vectors of chunks that have not changed
    if COLLECTION_NAME in names:
        old = client.get_collection(COLLECTION_NAME)
        if (old.metadata or {}).get("embedding_model") == EMBEDDING_MODEL:
            got = old.get(include=["embeddings"])
            known = {i: v.tolist() for i, v in zip(got["ids"], got["embeddings"])}
    todo = [c for c in chunks if c.chunk_id not in known]
    print(f"      {len(chunks) - len(todo)} unchanged, {len(todo)} to embed", flush=True)
    if todo:
        for c, v in zip(todo, embed_texts([c.embed_text for c in todo], show_progress=True)):
            known[c.chunk_id] = v.tolist()
    tmp = f"{COLLECTION_NAME}_new"
    if tmp in names:
        client.delete_collection(tmp)
    col = client.create_collection(tmp, metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL})
    for a in range(0, len(chunks), 256):
        part = chunks[a:a + 256]
        col.add(
            ids=[c.chunk_id for c in part],
            embeddings=[known[c.chunk_id] for c in part],
            documents=[c.text for c in part],
            metadatas=[{
                "context": c.context, "section_title": c.section_title, "chapter": c.chapter,
                "campus": c.campus, "program": c.program, "page_num": c.page_num,
                "content_type": c.content_type, "has_table": c.has_table,
            } for c in part],
        )
    if col.count() != len(chunks):
        raise RuntimeError(f"Only {col.count()} of {len(chunks)} chunks were stored; the old index was kept.")
    if COLLECTION_NAME in names:
        client.delete_collection(COLLECTION_NAME)
    col.modify(name=COLLECTION_NAME)
    return col.count()


@lru_cache(maxsize=1)
def get_collection():
    try:
        col = get_client().get_collection(COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError(f"The search index has not been built yet. {_REBUILD}") from exc
    built_with = (col.metadata or {}).get("embedding_model")
    if built_with != EMBEDDING_MODEL:
        raise RuntimeError(f"The index was built with '{built_with or 'an older version'}' but config.py uses "
                           f"'{EMBEDDING_MODEL}'. {_REBUILD}")
    if not col.count():
        raise RuntimeError(f"The search index is empty. {_REBUILD}")
    return col


def all_chunks() -> Dict[str, Tuple[str, dict]]:
    """Every stored chunk as id -> (text, metadata); used by the keyword index."""
    got = get_collection().get(include=["documents", "metadatas"])
    return {i: (d, m) for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])}


def vector_search(query_vector: List[float], n: int) -> List[str]:
    """Ids of the `n` nearest chunks, best first."""
    return get_collection().query(query_embeddings=[query_vector], n_results=n, include=["distances"])["ids"][0]
