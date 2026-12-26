"""Check that every expected answer in questions.json really is on the pages it cites."""
import json, re, sys
from pathlib import Path
import fitz
ROOT = Path(__file__).resolve().parent.parent
norm = lambda s: re.sub(r"[^a-z0-9@%]+", "", s.lower())
doc = fitz.open(ROOT / "prospectus.pdf")
def page(n):
    f = ROOT / f"data/page_overrides/page_{n:03}.md"
    return norm(doc[n - 1].get_text() + (f.read_text(encoding="utf-8") if f.exists() else ""))
bad = 0
items = [it for name in ("questions", "questions_heldout")
         for it in json.loads((ROOT / f"eval/{name}.json").read_text(encoding="utf-8"))]
for it in items:
    ok = any(all(norm(m) in page(p) for m in it["must"]) or any(norm(a) in page(p) for a in it.get("alt", [])) for p in it["pages"])
    if not ok:
        bad += 1; print("NOT ON PAGE:", it["q"], it["pages"], [m for m in it["must"] if norm(m) not in page(it["pages"][0])])
print("bad:", bad); sys.exit(bool(bad))
