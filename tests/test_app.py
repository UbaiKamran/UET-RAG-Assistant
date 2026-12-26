"""Offline tests (no API calls, no models).   Run:  python -m unittest discover tests"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fitz
import groq
import httpx

from app import rag_chain, ui
from app.prompts import NOT_FOUND, build_user_prompt, system_prompt
from config import GROQ_MODELS, MAX_CHUNK_TOKENS, PDF_PATH, PROSPECTUS_PAGES
from ingestion.chunker import chunk_blocks
from ingestion.pdf_parser import Block, _parse_page
from retrieval.retriever import BM25, RetrievedChunk, parse_query

words = lambda s: len(s.split())


def page_blocks(*numbers):
    carry, out = None, []
    with fitz.open(PDF_PATH) as doc:
        for n in numbers:
            blocks, carry = _parse_page(doc[n - 1], n, carry)
            out += blocks
    return out


@unittest.skipUnless(PDF_PATH.exists(), "prospectus.pdf not present")
class Parser(unittest.TestCase):
    def test_side_by_side_semesters_are_separated(self):
        sems = {b.text: b.rows for b in page_blocks(59) if b.kind == "curriculum"}
        self.assertEqual(len(sems), 8)
        self.assertIn("ME-111 | Thermodynamics-I | Th 3, Pr 0", sems["Year 1, Semester 1"])
        self.assertFalse(any("IS-104" in r for r in sems["Year 1, Semester 1"]))
        self.assertIn("CSC-106 & CSC-106L | Application of Information & Communication Technologies | Th 2, Pr 1",
                      sems["Year 1, Semester 1"])

    def test_mislabelled_second_semester(self):         # the PDF prints "Semester 1" twice
        self.assertIn("Year 1, Semester 2", [b.text for b in page_blocks(87)])

    def test_fee_table_and_hidden_text(self):
        blocks = page_blocks(240)
        text = "\n".join([b.text for b in blocks] + [r for b in blocks for r in b.rows])
        self.assertIn("Second Semester (Spring) | 72,260 | 113,040", text)
        self.assertNotIn("68,067", text)                # invisible, outdated fee

    def test_table_header_continues_on_next_page(self):
        table = next(b for b in page_blocks(241, 242) if b.page_num == 242 and b.kind == "table")
        self.assertTrue(table.header.startswith("Campus | Program"))
        self.assertIn("Lahore main campus (LHR) | Civil Engineering | 86 | 91 | 80 | 250", table.rows)

    def test_columns_keep_role_and_name_together(self):
        lines = [b.text for b in page_blocks(34)]
        self.assertEqual(lines[lines.index("Chairman") + 1], "Prof. Dr. Syed Abdul Rahman Kashif")


class Chunker(unittest.TestCase):
    def test_context_resets_between_chapters(self):
        chunks = chunk_blocks([
            Block("campus", 10, "FAISALABAD CAMPUS"), Block("chapter", 11, "DEPARTMENT OF PHYSICS"),
            Block("text", 11, "Physics text long enough to be kept as a chunk."),
            Block("campus", 12, ""), Block("chapter", 13, "FEE REGULATIONS"),
            Block("text", 13, "Fee text long enough to be kept as a chunk."),
        ], words)
        self.assertIn("Faisalabad", chunks[0].context)
        self.assertEqual((chunks[1].campus, chunks[1].chapter), ("", "Fee Regulations"))

    def test_long_table_repeats_header_and_respects_limit(self):
        chunks = chunk_blocks([Block("chapter", 1, "SEATS"),
                               Block("table", 1, header="Program | Seats", rows=[f"Program {i} | {i}" for i in range(400)])], words)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.text.startswith("Program | Seats") for c in chunks))
        self.assertTrue(all(words(c.text) <= MAX_CHUNK_TOKENS for c in chunks))
        self.assertEqual(sum(c.text.count("\n") for c in chunks), 400)


class Query(unittest.TestCase):
    def test_semester_and_campus(self):
        for q in ("3rd semester CS at KSK", "third semester cs ksk", "Semester 3 computer science new campus"):
            p = parse_query(q)
            self.assertEqual((p.semester, p.campus), (3, "New Campus"), q)
        self.assertIsNone(parse_query("fee of 5th semester").semester)

    def test_shorthand_matches_whole_words_only(self):
        self.assertIn("Computer Science", parse_query("cs chairman").text)
        for q in ("physics chairman", "economics course"):      # the old code matched "cs" in both
            self.assertNotIn("Computer Science", parse_query(q).text)

    def test_bm25(self):
        index = BM25({"a": "ME-111 Thermodynamics", "b": "Hostel fees and dormitories"})
        self.assertEqual(index.search("hostel fee", 5), ["b"])
        self.assertEqual(index.search("me-111", 5)[0], "a")


def chunk(page=240):
    return RetrievedChunk("First semester 54,050", "Fee", page, "table", "", "Fees", "UET > Fees", 1.0)


def http_error(cls, status):
    return cls("x", response=httpx.Response(status, request=httpx.Request("POST", "http://x")), body=None)


def events(*tokens):
    return [NS(choices=[NS(delta=NS(content=t), finish_reason=None)]) for t in tokens]


class Generation(unittest.TestCase):
    def run_answer(self, outcomes, question="What is the first semester fee?", history=None):
        client = mock.Mock()
        client.chat.completions.create.side_effect = outcomes
        search = mock.Mock(return_value=[chunk()])
        patches = mock.patch.multiple(rag_chain, get_client=lambda: client, retrieve=search)
        patches.start()                 # stays active while the reply streams
        self.addCleanup(patches.stop)
        reply = rag_chain.answer(question, history)
        return reply, lambda: "".join(reply.stream()), client, search

    def test_streams(self):
        reply, text, *_ = self.run_answer([events("Rs ", "54,050 (p.", " 240)")])
        self.assertEqual(text(), "Rs 54,050 (p. 240)")
        self.assertEqual(reply.model, GROQ_MODELS[0])

    def test_falls_back_when_model_is_retired_or_limited(self):
        for error in (http_error(groq.NotFoundError, 404), http_error(groq.RateLimitError, 429)):
            reply, text, *_ = self.run_answer([error, events("ok (p. 240)")])
            self.assertEqual((text(), reply.model, reply.error), ("ok (p. 240)", GROQ_MODELS[1], False))

    def test_answer_without_pages_lists_the_pages_searched(self):
        for uncited in ("Rs 54,050", "Rs 54,050 (p. 999)"):         # none, or a page that was never retrieved
            reply, text, *_ = self.run_answer([events(uncited)])
            full = text()
            self.assertTrue(full.endswith("*Prospectus pages searched for this answer: p. 240*"), full)
            self.assertEqual([s.page_num for s in rag_chain.cited_sources(full, reply.sources)], [240])
        _, text, *_ = self.run_answer([events(NOT_FOUND)])
        self.assertEqual(text(), NOT_FOUND)

    def test_all_models_down_gives_a_clean_message(self):
        reply, text, *_ = self.run_answer([http_error(groq.RateLimitError, 429)] * len(GROQ_MODELS))
        self.assertIn("wait about a minute", text())
        self.assertTrue(reply.error)

    def test_bad_key(self):
        _, text, *_ = self.run_answer([http_error(groq.AuthenticationError, 401)])
        with self.assertRaises(rag_chain.ConfigError):
            text()

    def test_follow_up_is_rewritten_before_searching(self):
        rewritten = NS(choices=[NS(message=NS(content="What is the hostel fee?"))])
        history = [{"role": "user", "content": "first semester fee?"}, {"role": "assistant", "content": "Rs 54,050"}]
        *_, search = self.run_answer([rewritten], "and what about hostel?", history)
        search.assert_called_once_with("What is the hostel fee?")

    def test_urdu_question_asks_for_an_urdu_reply(self):
        rewritten = NS(choices=[NS(message=NS(content="What is the first semester fee?"))])
        for question, wanted in (("First semester ki fee kitni hai?", "in Roman Urdu.)"), ("فیس کتنی ہے؟", "in Urdu.)")):
            reply, *_ = self.run_answer([rewritten], question)
            self.assertIn(wanted, reply._messages[-1]["content"])
        reply, *_ = self.run_answer([], "What is the first semester fee?")
        self.assertNotIn("Write the reply", reply._messages[-1]["content"])

    def test_two_part_question_searches_both_parts(self):
        *_, search = self.run_answer([], "Who is the HOD of civil engineering and what programs are offered?", None)
        self.assertIn(mock.call("Who is the HOD of civil engineering"), search.call_args_list)
        self.assertEqual(search.call_count, 2)

    def test_small_talk_skips_search(self):
        _, text, client, search = self.run_answer([], "hello!")
        self.assertIn("Hello", text())
        search.assert_not_called()

    def test_cited_sources(self):
        sources = [chunk(8), chunk(39), chunk(240)]
        pages = lambda t: [s.page_num for s in rag_chain.cited_sources(t, sources)]
        self.assertEqual(pages("Dr. X (p. 39) and (p. 8)"), [8, 39])
        self.assertEqual(pages("see (pp. 8, 240)"), [8, 240])
        self.assertEqual(pages("Rs 39 only"), [])
        self.assertEqual(pages(NOT_FOUND), [])

    def test_model_markers_are_removed_while_streaming(self):
        clean = lambda *tokens: "".join(rag_chain.clean_markers(iter(tokens)))
        self.assertEqual(clean("Yes (p. 197) ", "【Pass", "age 4】", ".\n\n", "Next"), "Yes (p. 197).\n\nNext")
        self.assertEqual(clean("Fee ", "【p. 240】."), "Fee (p. 240).")
        self.assertEqual(clean("a", " b", " \n", "c 【open"), "a b \nc 【open")
        for messy, tidy in (
            ("Yes (Passage 1†p. 197).", "Yes (p. 197)."), ("Yes 【Passage 1†p. 197】.", "Yes (p. 197)."),
            ("Yes (Passage\u202f1†p.\u202f197).", "Yes (p.\u202f197)."), ("Yes 【1†p. 197】.", "Yes (p. 197)."),
            ("Min 50 % (Passage 1, p. 20; Passage 2, p. 20).", "Min 50 % (p. 20)."),
            ("Both (Passage 1, p. 8; Passage 2, p. 39).", "Both (p. 8; p. 39)."), ("Yes (Passages 1 and 4).", "Yes."),
            ("| First year = 50 % <br> Matric = 17 % |", "| First year = 50 %, Matric = 17 % |"),
            ("| • Test<br>• Matric<br/>• Inter |", "| • Test, Matric, Inter |"),
            ("B.Sc. (Hons) [LHR] and 5 < 6, x <b", "B.Sc. (Hons) [LHR] and 5 < 6, x <b"),
        ):
            self.assertEqual(clean(messy), tidy)
            self.assertEqual(clean(*messy), tidy)               # one character at a time

    def test_model_never_sees_passage_numbers(self):
        prompt = build_user_prompt([chunk(8), chunk(240)], "fee?")
        self.assertIn("[p. 240 | UET > Fees]", prompt)
        self.assertNotRegex(prompt, r"Passage \d")

    def test_prompt_has_the_exact_refusal(self):
        self.assertIn(NOT_FOUND, system_prompt())


class Interface(unittest.TestCase):
    def test_scale_marks_and_labels(self):
        html = ui.cited_pages([240, 20, 241, 240], fresh=True)
        self.assertEqual(html.count("strip-mark"), 3)
        self.assertIn(">20</span>", html)
        self.assertIn(">240, 241</span>", html)

    def test_page_count_matches_the_pdf(self):
        if PDF_PATH.exists():
            with fitz.open(PDF_PATH) as doc:
                self.assertEqual(len(doc), PROSPECTUS_PAGES)

    def test_stylesheet_survives_streamlit(self):       # Streamlit drops a stylesheet that contains "<"
        self.assertNotIn("<", ui.CSS_FILE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
