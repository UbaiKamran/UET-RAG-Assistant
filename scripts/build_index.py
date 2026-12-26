"""
scripts/build_index.py - build the search index from prospectus.pdf.

    python scripts/build_index.py              # parse, chunk, embed, store
    python scripts/build_index.py --dry-run    # parse and chunk only, show stats

Run it once, and again whenever the PDF, a page override, or the chunking /
embedding settings change. It is safe to re-run: the old index is replaced only
after the new one is complete. No API key is needed.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import PDF_PATH  # noqa: E402
from ingestion.chunker import chunk_blocks  # noqa: E402
from ingestion.pdf_parser import parse_pdf  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the prospectus search index.")
    ap.add_argument("--dry-run", action="store_true", help="show statistics without touching the index")
    ap.add_argument("--workers", type=int, default=4, help="parallel PDF-parsing processes")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    if not PDF_PATH.exists():
        sys.exit(f"ERROR: PDF not found at {PDF_PATH}")

    t0 = time.time()
    print("[1/3] Parsing PDF ...", flush=True)
    blocks = parse_pdf(PDF_PATH, workers=args.workers)
    print(f"      {len(blocks)} blocks in {time.time() - t0:.0f}s", flush=True)

    from retrieval.embedder import count_tokens, max_tokens
    print("[2/3] Chunking ...", flush=True)
    chunks = chunk_blocks(blocks, count_tokens)
    sizes = sorted(count_tokens(c.embed_text) for c in chunks)
    too_long = sum(s > max_tokens() - 2 for s in sizes)
    print(f"      {len(chunks)} chunks, median {sizes[len(sizes) // 2]} tokens, longest {sizes[-1]} "
          f"(model limit {max_tokens()})")
    print("     ", dict(Counter(c.content_type for c in chunks)))
    if too_long:
        print(f"      WARNING: {too_long} chunks exceed the model limit; lower MAX_CHUNK_TOKENS")
    if args.dry_run:
        return

    from retrieval.vector_store import replace_index
    print("[3/3] Embedding and storing ...", flush=True)
    n = replace_index(chunks)
    print(f"\nDone: {n} chunks indexed in {time.time() - t0:.0f}s.\nStart the app:  streamlit run app/main.py")


if __name__ == "__main__":
    main()
