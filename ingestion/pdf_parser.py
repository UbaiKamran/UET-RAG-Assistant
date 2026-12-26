"""
ingestion/pdf_parser.py - turn the prospectus PDF into a flat list of Blocks.

Uses PyMuPDF because its native reading order keeps multi-column faculty lists
intact, and its font data tells real headings from ordinary text.

Block kinds
    campus      divider page such as "FAISALABAD CAMPUS"
    chapter     large bold title, e.g. "DEPARTMENT OF CIVIL ENGINEERING"
    heading     bold sub-heading
    text        one line of body text
    table       header + rows
    curriculum  the course list of ONE semester
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import fitz  # PyMuPDF

from config import PAGE_OVERRIDES_DIR
from ingestion.ocr_fallback import ocr_page

logger = logging.getLogger(__name__)

HEADER_BOTTOM, FOOTER_TOP = 31, 556      # running header / page number, in points
MIN_TABLE_DRAWINGS = 12                  # fewer vector shapes => no ruled table


@dataclass
class Block:
    kind: str
    page_num: int
    text: str = ""
    header: str = ""                                # tables: header row
    rows: List[str] = field(default_factory=list)   # tables / curriculum


@dataclass
class Seg:
    """A run of text with one position (roughly one table cell or one line)."""
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    size: float
    bold: float                                     # share of bold characters

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


# ---------------------------------------------------------------------------
# Text segments
# ---------------------------------------------------------------------------

def _clean(text: str) -> str:
    text = text.replace("\uf0b7", "•").replace("●", "•").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _segments(page) -> List[Seg]:
    segs: List[Seg] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            run: List[dict] = []
            runs = [run]
            for sp in line["spans"]:
                if not sp["text"].strip():
                    continue
                if sp["color"] == 0xFFFFFF and sp["size"] < 6:
                    continue        # invisible leftovers (page 240 hides an outdated fee row)
                if run and sp["bbox"][0] - run[-1]["bbox"][2] > 6:
                    run = []
                    runs.append(run)
                run.append(sp)
            for r in runs:
                if not r:
                    continue
                # keep the spaces between spans of one run ("1" "st" " Semester")
                text = ""
                for i, sp in enumerate(r):
                    if i and sp["bbox"][0] - r[i - 1]["bbox"][2] > 1 and not text.endswith(" "):
                        text += " "
                    text += sp["text"]
                n = sum(len(sp["text"].strip()) for sp in r)
                segs.append(Seg(
                    r[0]["bbox"][0], min(s["bbox"][1] for s in r),
                    r[-1]["bbox"][2], max(s["bbox"][3] for s in r),
                    _clean(text), max(s["size"] for s in r),
                    sum(len(s["text"].strip()) for s in r if s["flags"] & 16) / n,
                ))
    return [s for s in segs if s.y1 > HEADER_BOTTOM and s.y0 < FOOTER_TOP and s.text
            and not s.text.startswith("Undergraduate Prospectus")]


# ---------------------------------------------------------------------------
# Semester course tables (two semesters printed side by side)
# ---------------------------------------------------------------------------

_SEM_RE = re.compile(r"^(?:semester\s*[-–]?\s*(\d+)|(\d+)\s*(?:st|nd|rd|th)\s+semester)$", re.I)
_YEAR_RE = re.compile(r"^year\s*[-–]?\s*\d", re.I)
_CODE_RE = re.compile(r"^(?:&\s*)?[A-Z][A-Za-z&.]{1,7}(?:[-–: ]\s*[A-Za-z]{1,4})?\s*[-–: ]?\s*\d|^[A-Z]{2,5}\s*[-–]\s*[xX]")


def _parse_semester_half(segs: List[Seg]) -> List[str]:
    """Course rows of one semester, as 'CODE | Title | Th 3, Pr 1'."""
    th = next((s for s in segs if s.text.lower() == "th"), None)
    pr = next((s for s in segs if s.text.lower() == "pr"), None)
    top = max([s.y1 for s in (th, pr) if s] or
              [s.y1 for s in segs if re.match(r"(course|subjec|credit)", s.text, re.I) and s.bold > .5] or [0])
    body = [s for s in segs if s.cy > top]

    def is_credit(s: Seg) -> bool:
        return bool(re.fullmatch(r"[\d\-–+.() ]{1,6}", s.text)) and (
            any(c and abs(s.cx - c.cx) < 14 for c in (th, pr)) if (th or pr) else s.x0 > segs[0].x0 + 150)

    credits = [s for s in body if is_credit(s)]
    other = [s for s in body if not is_credit(s)]

    # One course per distinct credit-hour baseline
    anchors: List[float] = []
    for s in sorted(credits, key=lambda s: s.cy):
        if not anchors or s.cy - anchors[-1] > 4:
            anchors.append(s.cy)
    if not anchors:
        return []

    rows = [{"code": [], "title": [], "cr": []} for _ in anchors]
    nearest = lambda y: min(range(len(anchors)), key=lambda i: abs(anchors[i] - y))
    for s in credits:
        rows[nearest(s.cy)]["cr"].append(s)
    left = min((s.x0 for s in other), default=0)
    for s in sorted(other, key=lambda s: (s.y0, s.x0)):
        is_code = s.x0 < left + 30 and (_CODE_RE.match(s.text) or s.text.startswith("&"))
        rows[nearest(s.cy)]["code" if is_code else "title"].append(s)

    out = []
    for r in rows:
        crs = []
        for s in sorted(r["cr"], key=lambda s: s.x0):
            label = "Th" if th and (not pr or abs(s.cx - th.cx) < abs(s.cx - pr.cx)) else "Pr" if pr else ""
            crs.append(f"{label} {s.text}".strip())
        code = " ".join(s.text for s in r["code"])
        title = " ".join(s.text for s in r["title"])
        if code or title:
            out.append(" | ".join(p for p in (code, title, ", ".join(crs)) if p))
    return out


def _curriculum_blocks(segs: List[Seg], page_num: int, tables) -> Tuple[list, List[Tuple[float, float]]]:
    """Return [(y, Block)] for every semester on the page, and the y-ranges they cover."""
    labels = [(s, int(m.group(1) or m.group(2))) for s in segs if (m := _SEM_RE.match(s.text))]
    bands: List[List[Tuple[Seg, int]]] = []         # labels printed on the same line
    for lab in sorted(labels, key=lambda l: l[0].cy):
        if bands and abs(bands[-1][0][0].cy - lab[0].cy) < 6:
            bands[-1].append(lab)
        else:
            bands.append([lab])
    out, used = [], []
    for i, band in enumerate(bands):
        y = band[0][0].y0
        ends = [b[0][0].y0 for b in bands[i + 1:i + 2]]
        ends += [s.y0 for s in segs if _YEAR_RE.match(s.text) and s.y0 > y + 5][:1]
        ends += [t.y1 for t in tables if t.y0 - 2 <= y <= t.y1]
        end = min(ends, default=FOOTER_TOP)
        area = [s for s in segs if y + 6 < s.cy < end and s not in (b[0] for b in band)]
        band.sort(key=lambda b: b[0].x0)

        if len(band) > 1:   # boundary = right edge of the left half's credit column
            course = [s for s in area if re.match(r"course", s.text, re.I) and s.bold > .5 and s.cx > 250]
            right_start = min((s.x0 for s in course), default=(band[0][0].cx + band[1][0].cx) / 2)
            split = max((s.x1 for s in area if s.text.lower() == "pr" and s.x1 < right_start),
                        default=right_start - 12) + 4
            halves = [[s for s in area if s.cx < split], [s for s in area if s.cx >= split]]
            nums = [band[0][1], band[1][1]]
            if nums[0] == nums[1]:          # the PDF prints "Semester 1 | Semester 1"
                nums[1] += 1
        else:
            halves, nums = [area], [band[0][1]]
        for n, half in zip(nums, halves):
            rows = _parse_semester_half(half) if half else []
            if rows:
                out.append((y, Block("curriculum", page_num, f"Year {(n + 1) // 2}, Semester {n}", rows=rows)))
        used.append((y - 1, end + 1))
        used += [(s.y0 - 1, s.y1 + 1) for s in segs if _YEAR_RE.match(s.text) and abs(s.y0 - y) < 25]
    return out, used


# ---------------------------------------------------------------------------
# Ordinary tables
# ---------------------------------------------------------------------------

_CAMPUS_CODES = {
    "LHR": "Lahore main campus (LHR)", "KSK": "KSK New Campus", "FSD": "Faisalabad (FSD)",
    "NWL": "Narowal (NWL)", "RCET": "Rachna Gujranwala (RCET)",
}
# The seat table's printed header is a three-level merge that no extractor reads well.
_SEATS_HEADER = ["Campus", "Program", "Seats A1 / A1-M (subsidized open merit)", "Seats A2 / A2-M (partially subsidized)",
                 "Seats in all other categories (reserved)", "Total seats 2026 (excluding NM)"]


def _cell(c: Optional[str]) -> str:
    c = _clean(c or "").replace("|", "/")
    return _CAMPUS_CODES.get(c, c)


def _looks_like_header(cells: List[str]) -> bool:
    return (len(cells) > 1 and all(len(c) <= 90 for c in cells)
            and not _CODE_RE.match(cells[0]) and cells[0] not in _CAMPUS_CODES.values()
            and not any(re.fullmatch(r"[\d,.\-–()+ ]+", c) for c in cells))


def _table_block(grid, page_num: int, carry: Optional[dict]) -> Tuple[Optional[List[Block]], Optional[dict]]:
    """Convert a raw grid into Blocks. Returns (None, carry) if it is really just text."""
    raw = [[_cell(c) for c in row] for row in grid]
    none = [[c is None for c in row] for row in grid]
    keep = [i for i, r in enumerate(raw) if any(r)]
    raw, none = [raw[i] for i in keep], [none[i] for i in keep]
    compact = [[c for c in r if c] for r in raw]
    width = max((len(c) for c in compact), default=0)
    if width <= 1 or (len(raw) <= 2 and width <= 4):
        return None, carry
    ncols = len(raw[0])

    titles, i = [], 0
    while i < len(raw) and len(compact[i]) == 1:        # leading full-width title rows
        titles.append(compact[i][0])
        i += 1

    header: Optional[List[str]] = None
    pos: List[float] = []
    if i < len(raw) and _looks_like_header(compact[i]):
        pos = [k for k, c in enumerate(raw[i]) if c]
        header = [raw[i][k] for k in pos]
        i += 1
        while i < len(raw) and not raw[i][0] and len(compact[i]) > 1 and none[i][0]:
            extra = [k for k, c in enumerate(raw[i]) if c]      # second/third header row
            for k in extra:
                if k not in pos:
                    parent = max((q for q in range(len(pos)) if pos[q] <= k), default=0)
                    if all(p != k for p in pos) and len(extra) > 1:
                        pos.insert(parent + 1, k)
                        header.insert(parent + 1, "")
                j = pos.index(k)
                header[j] = f"{header[j]} {raw[i][k]}".strip()
            i += 1
        missing = width - len(header)
        if 0 < missing <= 2 and pos[0] >= missing and i < len(raw):     # unlabelled code / title columns
            full = next(r for r, c in zip(raw, compact) if len(c) == width)
            lead = [k for k, c in enumerate(full) if c and k < pos[0]][:missing]
            if len(lead) == missing:
                header, pos = (["Code", "Title"] if missing == 2 else ["No."]) + header, lead + pos
        if any("Seats program wise" in h for h in header):
            header, pos = list(_SEATS_HEADER), []
            while i < len(raw) and raw[i][0] not in _CAMPUS_CODES.values():
                i += 1                                          # rest of the printed header
        carry = {"page": page_num, "header": header, "pos": pos, "ncols": ncols}
    elif carry and page_num - carry["page"] <= 1 and len(carry["header"]) == width:
        header, pos = carry["header"], []                       # continued from previous page
        carry = {**carry, "page": page_num}
    else:
        carry = None

    rows = []
    for r, comp in zip(raw[i:], compact[i:]):
        if len(comp) == 1 and width > 2:
            rows.append(comp[0])
            continue
        if header and len(comp) != len(header):
            slots = [""] * len(header)
            where = pos or [k * (len(r) - 1) / max(1, len(header) - 1) for k in range(len(header))]
            for k, c in enumerate(r):
                if c:
                    j = min(range(len(where)), key=lambda q: abs(where[q] - k))
                    slots[j] = f"{slots[j]} {c}".strip()
            comp = slots
        rows.append(" | ".join(comp))
    out = [Block("heading", page_num, t) for t in titles]
    if rows:
        out.append(Block("table", page_num, header=" | ".join(header) if header else "", rows=rows))
    return out, carry


# ---------------------------------------------------------------------------
# Page assembly
# ---------------------------------------------------------------------------

_NOT_CAMPUS = re.compile(r"departments|rules|relating|examinations", re.I)
_BULLET = re.compile(r"^(?:•|[-–]|\(?[a-z]{1,4}\)|\(?[ivx]+[.)]|\d+(?:\.\d+)*[.)]?)$", re.I)

_LIST_ITEM = re.compile(r"^(?:•|[-–] |\(?[a-z]{1,4}\)|[ivx]+\. |\d+(?:\.\d+)*[.)]? |[PC]L?[EO]O?-?\d)", re.I)
_PERSON = re.compile(r"^(?:prof|dr|engr|mr|mrs|ms|miss)\b\.?", re.I)


def _markdown_blocks(md: str, page_num: int) -> List[Block]:
    """Read a page override written in simple Markdown."""
    blocks: List[Block] = []
    for line in md.splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"\|[\s\-|]+\|", line):
            continue
        if line.startswith("# "):
            blocks.append(Block("chapter", page_num, line[2:]))
        elif line.startswith("#"):
            blocks.append(Block("heading", page_num, line.lstrip("# ")))
        elif line.startswith("|"):
            row = " | ".join(c.strip() for c in line.strip("|").split("|"))
            if blocks and blocks[-1].kind == "table":
                blocks[-1].rows.append(row)
            else:
                blocks.append(Block("table", page_num, header=row))
        else:
            blocks.append(Block("text", page_num, line))
    return blocks


def _parse_page(page, page_num: int, carry):
    segs = _segments(page)
    found = page.find_tables().tables if len(page.get_drawings()) >= MIN_TABLE_DRAWINGS else []
    boxes = [fitz.Rect(t.bbox) for t in found]
    cur, bands = _curriculum_blocks(segs, page_num, boxes)

    # Which region does each segment belong to?
    in_band = lambda s: any(a <= s.cy <= b for a, b in bands)
    regions: List[Optional[List[Block]]] = []
    for t, box in zip(found, boxes):
        mid = (box.y0 + box.y1) / 2
        if any(a <= mid <= b or (box.y0 <= a and b <= box.y1 + 3) for a, b in bands):
            regions.append(None)        # already handled as curriculum (leftovers stay text)
            continue
        blocks, carry = _table_block(t.extract(), page_num, carry)
        regions.append(blocks)

    out: List[Block] = []
    done, cur_done = set(), False
    line: List[Seg] = []
    first = True

    def flush():
        nonlocal line, first
        if not line:
            return
        text = " ".join(s.text for s in line)
        size = max(s.size for s in line)
        chars = sum(len(s.text) for s in line)
        bold = sum(s.bold * len(s.text) for s in line) / chars
        kind = "text"
        if size > 30:
            kind = "campus"
        elif bold > .8 and (size >= 14.8 or (size >= 13.5 and first)) and len(text) < 130:
            kind = "chapter"
        elif bold > .8 and size >= 8.5 and len(text) <= 110 and re.search(r"[A-Za-z]{3}", text) \
                and not text.endswith((".", ",", ";")) and not _PERSON.match(text):
            kind = "heading"
        out.append(Block(kind, page_num, text))
        first, line = False, []

    for s in segs:
        if in_band(s):
            flush()
            if not cur_done:
                out += [b for _, b in cur]
                cur_done = True
            continue
        hit = next((i for i, b in enumerate(boxes) if regions[i] is not None
                    and b.x0 - 2 <= s.cx <= b.x1 + 2 and b.y0 - 2 <= s.cy <= b.y1 + 2), None)
        if hit is not None:
            flush()
            if hit not in done:
                done.add(hit)
                out += regions[hit]
            continue
        if line and (abs(line[-1].cy - s.cy) > 3 or s.x0 < line[-1].x0):
            # a bullet or number sits on its own baseline: glue it to the next line
            if not (len(line) == 1 and _BULLET.match(line[0].text) and abs(line[0].cy - s.cy) < 7):
                flush()
        line.append(s)
    flush()

    # Titles that wrap over two lines come out as two blocks of the same kind
    merged: List[Block] = []
    for b in out:
        if b.kind in ("chapter", "campus") and merged and merged[-1].kind == b.kind:
            merged[-1].text += " " + b.text
        elif b.kind == "text" and merged and merged[-1].kind == "text" and len(merged[-1].text) > 90 \
                and not merged[-1].text.endswith((".", ":", ";")) and not _LIST_ITEM.match(b.text):
            merged[-1].text += " " + b.text         # re-join a sentence wrapped at the margin
        else:
            merged.append(b)
    for b in merged:
        if b.kind == "campus" and _NOT_CAMPUS.search(b.text):
            b.text = "MAIN CAMPUS" if b.text.lower().startswith("department") else ""
    return merged, carry


def _parse_range(args) -> List[Block]:
    pdf_path, start, stop = args
    fitz.no_recommend_layout = True
    blocks: List[Block] = []
    carry = None
    with fitz.open(pdf_path) as doc:
        # One page early, so a table continued across the boundary keeps its header
        for i in range(max(0, start - 1), stop):
            n = i + 1
            override = PAGE_OVERRIDES_DIR / f"page_{n:03}.md"
            if override.exists():
                page_blocks = _markdown_blocks(override.read_text(encoding="utf-8"), n)
            else:
                page_blocks, carry = _parse_page(doc[i], n, carry)
                if not page_blocks:
                    text = ocr_page(str(pdf_path), i)
                    page_blocks = [Block("text", n, ln.strip()) for ln in text.splitlines() if ln.strip()]
                    if not page_blocks:
                        logger.warning("Page %d has no readable text (picture only) - skipped", n)
            if i >= start:
                blocks += page_blocks
    return blocks


def parse_pdf(pdf_path: str | Path, workers: int = 4) -> List[Block]:
    """Parse the whole PDF (in parallel) and return its Blocks in page order."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    with fitz.open(pdf_path) as doc:
        total = len(doc)
    step = max(1, total // (workers * 4))       # small jobs: table-heavy pages are uneven
    jobs = [(str(pdf_path), a, min(a + step, total)) for a in range(0, total, step)]
    if workers <= 1:
        parts = map(_parse_range, jobs)
        return [b for part in parts for b in part]
    with ProcessPoolExecutor(workers) as pool:
        return [b for part in pool.map(_parse_range, jobs) for b in part]
