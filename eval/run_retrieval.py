"""Score retrieval on questions.json (local, no API calls).

    python eval/run_retrieval.py            # scores this project
    python eval/run_retrieval.py --root DIR # scores another copy (e.g. a backup)

A question is a "hit" when one retrieved chunk comes from an expected page AND
contains the expected answer text.
"""
import argparse, json, logging, os, re, sys, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(HERE.parent))
ap.add_argument("-v", action="store_true", help="show what was retrieved for each miss")
args = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, args.root)
os.chdir(args.root)
logging.disable(logging.WARNING)
from retrieval.retriever import retrieve  # noqa: E402

norm = lambda s: re.sub(r"[^a-z0-9@%]+", "", s.lower())


def rank(item, chunks):
    for i, c in enumerate(chunks, 1):
        text = norm(f"{c.section_title} {c.text}")
        found = all(norm(m) in text for m in item["must"]) or any(norm(a) in text for a in item.get("alt", []))
        if c.page_num in item["pages"] and found:
            return i
    return 0


retrieve("warm up")
for name in ("questions", "questions_heldout"):
    items = json.loads((HERE / f"{name}.json").read_text(encoding="utf-8"))
    ranks, chars, t0 = [], 0, time.time()
    for it in items:
        res = retrieve(it["q"])
        r = rank(it, res)
        ranks.append(r)
        chars += sum(len(c.text) for c in res)
        if not r:
            print("MISS", it["q"], "| wanted", it["pages"], "| got", [c.page_num for c in res])
            if args.v:
                for c in res:
                    print(f"      {c.score:.3f} p{c.page_num} [{c.section_title[:50]}] {c.text[:90]!r}")
    n = len(items)
    print(f"{name}: hit@1 {sum(r == 1 for r in ranks)}/{n} | hit@3 {sum(0 < r <= 3 for r in ranks)}/{n} | "
          f"hit@5 {sum(0 < r <= 5 for r in ranks)}/{n} = {sum(0 < r <= 5 for r in ranks) / n:.0%} | hit@all {sum(r > 0 for r in ranks)}/{n} | "
          f"MRR {sum(1 / r for r in ranks if r) / n:.2f} | {(time.time() - t0) / n * 1000:.0f} ms/query | "
          f"~{chars / n / 4:.0f} context tokens\n", flush=True)
