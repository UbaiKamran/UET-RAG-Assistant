"""
ingestion/chunker.py - group parsed Blocks into retrieval-sized Chunks.

* Every chunk knows its campus > chapter > program > section. That path is
  embedded with the text, so "Year 1, Semester 1" is searchable as
  "B.Sc. Mechanical Engineering, main campus".
* One semester's course list is one chunk.
* Long tables are split between rows and the header is repeated.
* Sizes are counted with the embedding model's own tokenizer, so nothing is
  silently cut off when it is embedded.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Callable, List

from config import MAX_CHUNK_TOKENS, MIN_SECTION_TOKENS, OVERLAP_TOKENS, TARGET_CHUNK_TOKENS
from ingestion.pdf_parser import Block

CAMPUSES = {
    "MAIN": "Main Campus, Lahore",
    "NEW": "New Campus, Kala Shah Kaku (KSK)",
    "FAISALABAD": "Faisalabad Campus (FSD)",
    "RACHNA": "Rachna Campus, Gujranwala (RCET)",
    "NAROWAL": "Narowal Campus (NWL)",
}

_PROGRAM = re.compile(r"^(?:[a-z\d]+[.)]\s*)?(?:B\.?\s?S(?:c|\.)?|B\.?\s?Arch|BBA|BBIT|BID|Bachelor)\b", re.I)
_RANK = re.compile(
    r"^(?:dean|chair(?:man|person)|director|principal|head\b|hod\b|campus coordinator|"
    r"(?:associate |assistant |adjunct )?professors?\b|professors? emeritus|lecturers?|lab(?:oratory)? engineers?|"
    r"teaching (?:fellow|assistant|associate)s?|research (?:officer|associate|assistant)s?|visiting faculty|"
    r"instructors?|faculty(?: members)?$)", re.I)
_SKIP_PAGES = {2}       # table of contents: only names, it would pollute search results


@dataclass
class Chunk:
    chunk_id: str
    text: str
    context: str            # "campus > chapter > program > section"
    section_title: str
    chapter: str
    campus: str             # "" for university-wide pages
    program: str
    page_num: int
    content_type: str       # curriculum | table | faculty | affiliated | text
    has_table: bool

    @property
    def embed_text(self) -> str:
        return f"{self.context}\n{self.text}"


def _title(text: str) -> str:
    """SHOUTING HEADINGS -> Title Case, keeping short acronyms."""
    if text.upper() != text:
        return text
    small = {"of", "and", "for", "the", "in", "to", "at", "with", "or"}
    keep = {"UET", "UG", "KSK", "CNAMR", "RCET", "HEC", "ID", "II", "III", "IV"}
    out = []
    for i, w in enumerate(text.split()):
        core = re.sub(r"\W", "", w)
        out.append(w if core in keep else w.lower() if i and core.lower() in small else w[:1] + w[1:].lower())
    return " ".join(out)


def chunk_blocks(blocks: List[Block], count_tokens: Callable[[str], int]) -> List[Chunk]:
    chunks: List[Chunk] = []
    seen: set = set()
    campus = chapter = program = section = ""
    buf: List[str] = []
    buf_tokens = 0
    buf_section = ""        # section in force when the buffer was started
    buf_program = ""
    buf_page = 0
    fresh = False           # does the buffer hold anything besides overlap?

    def emit(text: str, page: int, sec: str, prog: str, ctype: str, has_table: bool) -> None:
        path = [p for p in ("UET", campus, chapter, prog, sec) if p]
        path = [p for i, p in enumerate(path) if p not in path[:i]]
        context = " > ".join(path)
        # Content-based id: unchanged chunks keep their id, so rebuilds can reuse their vectors
        chunk_id = hashlib.sha1(f"{page}|{context}|{text}".encode()).hexdigest()[:20]
        if chunk_id in seen:
            return
        seen.add(chunk_id)
        chunks.append(Chunk(
            chunk_id=chunk_id, text=text, context=context,
            section_title=sec or prog or chapter or "UET Prospectus", chapter=chapter, campus=campus,
            program=prog, page_num=page, content_type=ctype, has_table=has_table))

    def flush(overlap: bool = False) -> None:
        nonlocal buf, buf_tokens, fresh, buf_section, buf_program
        text = "\n".join(buf).strip()
        if fresh and len(re.sub(r"[\W_]", "", text)) >= 12:
            ctype = ("affiliated" if "AFFILIATED" in chapter.upper()
                     else "faculty" if buf_section.startswith("Faculty") else "text")
            emit(text, buf_page, buf_section, buf_program, ctype, False)
        tail: List[str] = []
        if overlap and buf and not buf[-1].startswith("**"):
            last = re.split(r"(?<=[.;:])\s+", buf[-1])[-1]
            tail = [last] if count_tokens(last) <= OVERLAP_TOKENS else []
        buf, fresh = tail, False
        buf_tokens = sum(count_tokens(t) for t in tail)
        buf_section, buf_program = section, program

    def add(line: str, page: int) -> None:
        nonlocal buf_tokens, fresh, buf_page, buf_section, buf_program
        for part in _split_long(line, count_tokens):
            n = count_tokens(part)
            if fresh and buf_tokens + n > MAX_CHUNK_TOKENS - 40 or \
                    fresh and buf_tokens > TARGET_CHUNK_TOKENS and not part.startswith("•"):
                flush(overlap=True)
            if not fresh:
                buf_page, buf_section, buf_program = page, section, program
            buf.append(part)
            buf_tokens += n
            fresh = True

    def emit_rows(header: str, rows: List[str], page: int, ctype: str) -> None:
        """Emit rows as one or more chunks, repeating the header line."""
        group: List[str] = []
        used = base = count_tokens(header)
        room = max(120, MAX_CHUNK_TOKENS - 60 - base)
        for row in (part for r in rows for part in _split_long(r, count_tokens, room)):
            n = count_tokens(row) + 1
            if group and used + n > MAX_CHUNK_TOKENS - 40:
                emit("\n".join([header, *group] if header else group), page, section, program, ctype, True)
                group, used = [], base
            group.append(row)
            used += n
        if group:
            emit("\n".join([header, *group] if header else group), page, section, program, ctype, True)

    page = 0
    for b in blocks:
        if b.page_num in _SKIP_PAGES:
            continue
        if b.page_num != page:              # keep page citations exact
            flush()
            page = b.page_num

        if b.kind == "campus":
            flush()
            campus = next((v for k, v in CAMPUSES.items() if k in b.text.upper()), "")
            chapter = program = section = ""

        elif b.kind == "chapter":
            flush()
            chapter, program, section = _title(b.text), "", ""
            buf_section = buf_program = ""

        elif b.kind == "heading":
            rank = bool(_RANK.match(b.text))
            if not rank and (buf_tokens >= MIN_SECTION_TOKENS or buf_section.startswith("Faculty")):
                flush()
            if rank:
                section = "Faculty members and staff"
            else:
                if _PROGRAM.match(b.text):
                    program = b.text
                section = _title(b.text)
            if not buf:
                buf_section, buf_program = section, program
            add(f"**{b.text}**", page)

        elif b.kind == "text":
            if section.startswith("Faculty members") and len(b.text) > 75:
                flush()                     # staff list is over, prose begins
                section = "About the department"
            add(b.text, page)

        else:                               # table / curriculum
            # Notes just above a table explain it; a lone heading is already its title
            titles: List[str] = []
            if fresh and buf_tokens < 90 and all(x.startswith("**") for x in buf):
                titles = [x.strip("*") for x in buf]
                buf, buf_tokens, fresh = [], 0, False
                if len(titles) > 1:
                    section = _title(titles[0])
            flush()
            if b.kind == "curriculum":
                name = program or section or chapter
                saved, section = section, f"{b.text} courses"
                emit_rows(f"{name} - {b.text} courses\nCourse code | Subject (pre-requisite) | Credit hours "
                          "(Th = theory, Pr = practical)", b.rows, page, "curriculum")
                section = saved
            else:
                notes = [f"**{t}**" for t in titles[1:]]
                emit_rows("\n".join(x for x in [*notes, b.header] if x), b.rows, page, "table")
    flush()
    return chunks


def _split_long(line: str, count_tokens: Callable[[str], int], limit: int = MAX_CHUNK_TOKENS - 80) -> List[str]:
    """Split a single over-long line at sentence ends, then at words."""
    if len(line) < limit or count_tokens(line) <= limit:
        return [line]
    words, out, cur = line.split(), [], []
    for w in words:
        cur.append(w)
        n = count_tokens(" ".join(cur)) if len(cur) % 10 == 0 or w.endswith((".", ";")) else 0
        if n > limit or (n > limit * .7 and w.endswith((".", ";"))):
            out.append(" ".join(cur))
            cur = []
    return out + ([" ".join(cur)] if cur else [])
