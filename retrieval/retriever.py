"""
retrieval/retriever.py - hybrid retrieval.

    question
      -> expand student shorthand (HOD, CS, "3rd semester", KSK ...)
      -> vector search (meaning)  +  BM25 keyword search (codes, names, numbers)
      -> merged by reciprocal rank fusion, nudged by campus / semester
      -> cross-encoder re-ranks the best candidates
      -> top K chunks that fit the context budget
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional

from config import CANDIDATES, MAX_CONTEXT_CHARS, RERANK_CANDIDATES, RERANK_MAX_TOKENS, RERANKER_MODEL, TOP_K
from retrieval.embedder import embed_query, load_cached_first
from retrieval.vector_store import all_chunks, vector_search

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    text: str
    section_title: str
    page_num: int
    content_type: str
    campus: str
    chapter: str
    context: str
    score: float            # higher = better


# ---------------------------------------------------------------------------
# Query understanding
# ---------------------------------------------------------------------------

# whole-word pattern -> words added to the query
_EXPAND = [
    (r"hod|head of (?:the )?department|heads?|chairman|chairperson", "chairman chairperson"),
    (r"vc", "Vice Chancellor"),
    (r"cs|bscs", "Computer Science"),
    (r"ai|bsai", "Artificial Intelligence"),
    (r"se|bsse", "Software Engineering"),
    (r"ds|bsds", "Data Science"),
    (r"ee|bsee", "Electrical Engineering"),
    (r"ce|cmpe", "Computer Engineering"),
    (r"mechatronics|mct", "Mechatronics & Control Engineering"),
    (r"bme|biomedical", "Bio-Medical Engineering Biomedical"),
    (r"crp", "City & Regional Planning"),
    (r"fsc|f\.sc|inter|ics", "Intermediate"),
    (r"o[ -]?levels?|a[ -]?levels?", "O and A Level equivalent"),
    (r"aggregate|merit formula|weightage", "merit determination percentage weight entrance test matric"),
    (r"ecat|entry test", "ECAT entrance test"),
    (r"deadline|last date|closing date", "last date submission of admission forms schedule"),
    (r"freeze|gap semester|defer", "deferred studies admission retention fee not registered in any subject"),
    (r"classes (?:start|begin|commence)|(?:start|begin) of classes|(?:start|beginning).{0,20}classes|classes.{0,12}(?:start|begin)",
     "regular classes commencement schedule"),
    (r"(?:how many|number of|total) .{0,25}seats?|seats? (?:in|for|at|are|available|allocation)", "allocation seats program total seats"),
    (r"(?:4|four)[ -]years?|(?:whole|entire|complete|full) degree|total fee", "Total 8 Semesters"),
    (r"(?:5|five)[ -]years?", "Total 10 Semesters"),
    (r"partially subsidi[sz]ed|self[ -]finance", "partially subsidize"),
    (r"fees?|tuition|cost|dues", "fee schedule"),
    (r"scholarships?|financial aid", "scholarship financial assistance tuition waiver"),
    (r"email|e-mail|phone|contact|number to call", "contact information office phone e-mail"),
    (r"subjects|syllabus|curriculum|scheme of stud(?:y|ies)", "courses"),
    (r"bus|buses|transport", "transport buses"),
    (r"hafiz", "Hafiz-e-Quran credit additional marks"),
]
_EXPAND = [(re.compile(rf"(?<![\w-])(?:{p})(?![\w-])", re.I), extra) for p, extra in _EXPAND]

_CAMPUS_WORDS = {
    "Main": r"main campus|lahore|lhr",
    "New Campus": r"ksk|kala shah kaku|new campus",
    "Faisalabad": r"faisalabad|fsd",
    "Rachna": r"rachna|rcet|gujranwala",
    "Narowal": r"narowal|nwl",
}
_CAMPUS_WORDS = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in _CAMPUS_WORDS.items()}

_ORDINALS = {w: i for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}
_NTH = {"first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th"}
_SEMESTER = re.compile(
    r"\b(?:semester\s*[-#]?\s*(\d{1,2})|(\d{1,2})(?:st|nd|rd|th)?\s+sem(?:ester)?|(" + "|".join(_ORDINALS) + r")\s+sem(?:ester)?)\b", re.I)
_NOT_COURSES = re.compile(r"\b(fee|fees|dues|cost|tuition|charges|migrat\w*|hostel)\b", re.I)


@dataclass
class ParsedQuery:
    text: str                   # original + expansions, used for searching
    question: str               # original wording, used for re-ranking
    campus: Optional[str]
    semester: Optional[int]


def parse_query(query: str) -> ParsedQuery:
    query = re.sub(r"\s+", " ", query).strip()
    query = re.sub(r"\b(first|second|third|fourth)(?= (?:merit )?(?:list|merit))",
                   lambda m: f"{m.group(1)} {_NTH[m.group(1).lower()]}", query, flags=re.I)
    extra = [words for pattern, words in _EXPAND if pattern.search(query)]
    campus = next((c for c, p in _CAMPUS_WORDS.items() if p.search(query)), None)
    semester = None
    m = _SEMESTER.search(query)
    if m and not _NOT_COURSES.search(query):
        semester = int(m.group(1) or m.group(2) or _ORDINALS[m.group(3).lower()])
        extra.append(f"Year {(semester + 1) // 2}, Semester {semester} courses")
    return ParsedQuery(" ".join([query, *extra]), query, campus, semester)


# ---------------------------------------------------------------------------
# Keyword index (BM25)
# ---------------------------------------------------------------------------

_STOP = set("a an and are as at be by can do does for from has have how i if in is it me my of on or "
            "that the there this to us was what when where which who will with you your tell about uet".split())


def tokenize(text: str) -> List[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in _STOP:
            continue
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        out.append(w)
    return out


class BM25:
    def __init__(self, docs: Dict[str, str], k1: float = 1.4, b: float = 0.6):
        self.postings: Dict[str, List[tuple]] = defaultdict(list)
        lengths = {}
        for doc_id, text in docs.items():
            counts = Counter(tokenize(text))
            lengths[doc_id] = sum(counts.values())
            for term, tf in counts.items():
                self.postings[term].append((doc_id, tf))
        n, avg = len(docs), sum(lengths.values()) / max(1, len(docs))
        self.idf = {t: math.log(1 + (n - len(p) + .5) / (len(p) + .5)) for t, p in self.postings.items()}
        self.norm = {d: k1 * (1 - b + b * ln / avg) for d, ln in lengths.items()}
        self.k1 = k1

    def search(self, query: str, n: int) -> List[str]:
        scores: Dict[str, float] = defaultdict(float)
        for term in set(tokenize(query)):
            for doc_id, tf in self.postings.get(term, ()):
                scores[doc_id] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.norm[doc_id])
        return sorted(scores, key=scores.get, reverse=True)[:n]


def _table_key(meta: dict) -> tuple:
    return meta["page_num"], meta["context"]


@lru_cache(maxsize=1)
def _store():
    chunks = all_chunks()
    siblings: Dict[tuple, List[str]] = defaultdict(list)
    for cid, (_, m) in chunks.items():
        if m["content_type"] == "table":
            siblings[_table_key(m)].append(cid)
    return chunks, BM25({i: f"{m['context']} {m['context']} {d}" for i, (d, m) in chunks.items()}), siblings


def warm_up() -> int:
    """Load the index and both models ahead of the first question; returns the chunk count."""
    chunks, _, _ = _store()
    retrieve("fee schedule")
    return len(chunks)


@lru_cache(maxsize=1)
def _reranker():
    if not RERANKER_MODEL:
        return None
    try:
        from sentence_transformers import CrossEncoder
        return load_cached_first(lambda **kw: CrossEncoder(RERANKER_MODEL, device="cpu", max_length=RERANK_MAX_TOKENS, **kw))
    except Exception as exc:                    # still useful without it
        logger.warning("Reranker unavailable, using fused ranking only: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def retrieve(query: str, top_k: int = TOP_K) -> List[RetrievedChunk]:
    """Return the best chunks for `query`, best first."""
    if not query.strip():
        return []
    q = parse_query(query)
    chunks, bm25, siblings = _store()

    fused: Dict[str, float] = defaultdict(float)
    for ranking in (vector_search(embed_query(q.text), CANDIDATES), bm25.search(q.text, CANDIDATES)):
        for rank, cid in enumerate(ranking):
            fused[cid] += 1 / (60 + rank)

    def prior(cid: str) -> float:
        """Small preference for the campus / semester that was asked about."""
        text, m = chunks[cid]
        p = 0.0
        campus = m["campus"]
        if q.campus:
            if campus:
                p += 1.0 if q.campus in campus else -1.0
        elif campus.startswith("Main"):
            p += 0.35                           # unspecified campus: main one first
        if q.semester:
            if m["content_type"] == "curriculum":
                p += 1.0 if f"Semester {q.semester} courses" in m["section_title"] else -1.0
        return p

    order = sorted(fused, key=lambda c: fused[c] + 0.006 * prior(c), reverse=True)[:RERANK_CANDIDATES]
    scores = {c: fused[c] * 100 + 0.6 * prior(c) for c in order}

    model = _reranker()
    if model is not None:
        pairs = [(q.question, f"{chunks[c][1]['context']}\n{chunks[c][0]}") for c in order]
        ce = model.predict(pairs, batch_size=12, show_progress_bar=False)
        by_ce = sorted(range(len(order)), key=lambda i: ce[i], reverse=True)
        ce_rank = {order[i]: r for r, i in enumerate(by_ce)}
        # Blend ranks: the reranker reads prose well, but underrates bare tables
        scores = {c: 1 / (8 + ce_rank[c]) + 1 / (8 + r) + 0.03 * prior(c) for r, c in enumerate(order)}

    chosen = sorted(scores, key=scores.get, reverse=True)[:top_k]
    # Long tables are stored in parts, and notes apart from their table: if one piece
    # ranks at the top, bring the table pieces from the same section too
    parts: List[str] = []
    for cid in chosen[:2]:
        parts += [c for c in siblings.get(_table_key(chunks[cid][1]), []) if c not in chosen and c not in parts][:2]

    results: List[RetrievedChunk] = []
    used = 0
    for cid in chosen + parts:
        text, m = chunks[cid]
        if results and used + len(text) > MAX_CONTEXT_CHARS:
            continue
        used += len(text)
        results.append(RetrievedChunk(
            text=text, section_title=m["section_title"], page_num=int(m["page_num"]),
            content_type=m["content_type"], campus=m["campus"], chapter=m["chapter"],
            context=m["context"], score=float(scores.get(cid, 0.0))))
    return results
