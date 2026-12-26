"""retrieval/embedder.py - local sentence-transformers embeddings (no API cost)."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import List

import numpy as np

from config import EMBEDDING_MODEL, QUERY_PREFIX

logger = logging.getLogger(__name__)


def load_cached_first(factory):
    """Load a Hugging Face model from disk; go online only if it isn't downloaded yet."""
    try:
        return factory(local_files_only=True)
    except Exception:
        if os.getenv("HF_HUB_OFFLINE") == "1":
            raise
        logger.info("Model not cached yet - downloading (first run only)")
        return factory(local_files_only=False)


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer
    logger.info("Loading embedding model %s", EMBEDDING_MODEL)
    return load_cached_first(lambda **kw: SentenceTransformer(EMBEDDING_MODEL, device="cpu", **kw))


def max_tokens() -> int:
    return get_model().max_seq_length


def count_tokens(text: str) -> int:
    return len(get_model().tokenizer.encode(text, add_special_tokens=False, verbose=False))


def embed_texts(texts: List[str], batch_size: int = 16, show_progress: bool = False) -> np.ndarray:
    return get_model().encode(texts, batch_size=batch_size, show_progress_bar=show_progress,
                              convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)


@lru_cache(maxsize=256)
def _embed_query(query: str) -> tuple:
    return tuple(embed_texts([QUERY_PREFIX + query])[0].tolist())


def embed_query(query: str) -> List[float]:
    return list(_embed_query(query))
