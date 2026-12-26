"""
config.py - every tunable value for the UET Prospectus RAG pipeline.

After changing anything under "PDF source", "Embedding" or "Chunking", rebuild
the index:  python scripts/build_index.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent   # paths work from any working directory

# --- PDF source -------------------------------------------------------------
PDF_PATH = ROOT / "prospectus.pdf"
# Hand-checked Markdown for pages that are pictures or have unusual layouts.
# A file named page_013.md replaces whatever is extracted from page 13.
PAGE_OVERRIDES_DIR = ROOT / "data" / "page_overrides"

# --- Embedding (local, free) ------------------------------------------------
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"      # 512-token window, 384 dims
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# --- Chunking (counted with the embedding model's own tokenizer) ------------
TARGET_CHUNK_TOKENS = 280       # start a new chunk around this size
MAX_CHUNK_TOKENS = 400          # hard cap; leaves room for the context header
MIN_SECTION_TOKENS = 110        # sections smaller than this are packed together
OVERLAP_TOKENS = 60             # last sentence is repeated (up to this size) when a section is split

# --- Vector store -----------------------------------------------------------
CHROMA_DIR = ROOT / "data" / "chroma_db"
COLLECTION_NAME = "prospectus_chunks"

# --- Retrieval --------------------------------------------------------------
TOP_K = 6                       # chunks passed to the LLM
CANDIDATES = 30                 # fetched from EACH of vector and keyword search
RERANK_CANDIDATES = 12          # fused candidates scored by the reranker
RERANK_MAX_TOKENS = 256         # text the reranker reads per candidate (speed)
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # None turns it off
MAX_CONTEXT_CHARS = 9000        # keeps a request inside Groq's free 8k tokens/min

# --- Generation (Groq) ------------------------------------------------------
# Tried in order: if one is retired or rate-limited, the next one is used.
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
REWRITE_MODEL = "openai/gpt-oss-20b"    # turns follow-ups into full questions
REASONING_EFFORT = "low"
MAX_TOKENS = 1200               # includes the model's hidden reasoning tokens
TEMPERATURE = 0.1
HISTORY_MESSAGES = 4            # earlier messages sent to the LLM
REQUEST_TIMEOUT = 45            # seconds

# --- App --------------------------------------------------------------------
PROSPECTUS_PAGES = 251          # pages in the PDF; the scale drawn in the UI
PROSPECTUS_SECTIONS = [         # (first page, label) for the scale in the UI
    (1, "Admission"), (34, "Lahore departments"), (164, "Other campuses"), (218, "Rules, fees"),
]
FEEDBACK_LOG = ROOT / "logs" / "feedback.jsonl"
MAX_QUESTION_CHARS = 500
