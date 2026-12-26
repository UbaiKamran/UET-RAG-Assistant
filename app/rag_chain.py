"""
app/rag_chain.py - one chat turn: understand -> retrieve -> generate.

answer() returns an Answer whose .stream() yields text as the model writes it.
Models in config.GROQ_MODELS are tried in order, so a retired or rate-limited
model does not take the app down.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import zip_longest
from typing import Iterator, List, Optional

import groq
from dotenv import load_dotenv

from app.prompts import NOT_FOUND, REWRITE_PROMPT, build_user_prompt, system_prompt
from config import (GROQ_MODELS, HISTORY_MESSAGES, MAX_QUESTION_CHARS, MAX_TOKENS, REASONING_EFFORT, REQUEST_TIMEOUT,
                    REWRITE_MODEL, ROOT, TEMPERATURE)
from retrieval.retriever import RetrievedChunk, retrieve

logger = logging.getLogger(__name__)
load_dotenv(ROOT / ".env")


class ConfigError(RuntimeError):
    """Something the owner of the app has to fix (missing or rejected API key)."""


@lru_cache(maxsize=1)
def get_client() -> groq.Groq:
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not key or key.startswith("your_"):
        raise ConfigError("GROQ_API_KEY is not set. Add it to the .env file (see .env.example).")
    return groq.Groq(api_key=key, timeout=REQUEST_TIMEOUT, max_retries=0)   # we switch model instead


def _options(model: str) -> dict:
    """gpt-oss models think before answering; keep that short and out of the reply."""
    return {"reasoning_effort": REASONING_EFFORT, "include_reasoning": False} if "gpt-oss" in model else {}


# ---------------------------------------------------------------------------
# Understanding the message
# ---------------------------------------------------------------------------

_SMALL_TALK = [
    (re.compile(r"^(hi+|hello+|hey+|salam|assalam[\w\s-]*|aoa|good (morning|afternoon|evening))[\s!.]*$", re.I),
     "Hello! 👋 Ask me about UET admissions, merit, fees, seats, departments, faculty or course outlines."),
    (re.compile(r"^(thanks?( you)?( so much)?|thank u|thx|shukriya|jazak\w*[\w\s]*|ok(ay)?|great|nice)[\s!.]*$", re.I),
     "You're welcome! Ask me anything else about UET."),
]
_FOLLOW_UP = re.compile(
    r"\b(it|its|they|them|their|he|she|his|her|him|this|that|these|those|there|same|above|previous|also|else|more|"
    r"what about|how about|and (?:in|at|for|what|the))\b|^(and|or|but|why|then|so)\b", re.I)
_ROMAN_URDU = re.compile(
    r"\b(kya|kia|hai|hain|kitn[iea]|kab|kaise|kesy|kahan|kon|kaun|mein|mai|nahi|nahin|chahiye|hoga|hogi|batao|bata|"
    r"ka|ki|ke|ko|aur|mujhe|liye|karna|sakt[aei])\b", re.I)


def _urdu(question: str) -> str:
    """"Urdu", "Roman Urdu", or "" for anything else."""
    if re.search(r"[\u0600-\u06FF]", question):
        return "Urdu"
    return "Roman Urdu" if len(_ROMAN_URDU.findall(question)) >= 2 else ""


def _needs_rewrite(question: str, history: List[dict]) -> bool:
    if _urdu(question):
        return True
    return bool(history) and (len(question.split()) <= 4 or bool(_FOLLOW_UP.search(question)))


def _trim(history: List[dict], limit: int = 700) -> List[dict]:
    """Recent turns only, shortened, and only the fields the API accepts."""
    return [{"role": m["role"], "content": m["content"][:limit]}
            for m in history[-HISTORY_MESSAGES:] if m.get("content") and not m.get("error")]


def standalone_question(question: str, history: List[dict]) -> str:
    """Make a follow-up ("what about KSK?") or Urdu message searchable."""
    if not _needs_rewrite(question, history):
        return question
    talk = "\n".join(f"{m['role']}: {m['content']}" for m in _trim(history, 400))
    try:
        r = get_client().chat.completions.create(
            model=REWRITE_MODEL, temperature=0, max_completion_tokens=300, **_options(REWRITE_MODEL),
            messages=[{"role": "system", "content": REWRITE_PROMPT},
                      {"role": "user", "content": f"Conversation:\n{talk or '(none)'}\n\nLast message: {question}"}])
        text = " ".join((r.choices[0].message.content or "").split()).strip(' "')
        return text[:MAX_QUESTION_CHARS] or question
    except groq.APIError as exc:
        logger.warning("Question rewrite failed (%s); searching with the original wording", type(exc).__name__)
        # Best effort without the LLM: search with the previous question as context
        previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        return f"{previous} {question}".strip()[:MAX_QUESTION_CHARS]


_SECOND_PART = re.compile(r"(?:,| and|\?)\s+(?=(?:what|who|when|where|which|how|is|are|does|do|can)\b)", re.I)


def find_passages(query: str) -> List[RetrievedChunk]:
    """Retrieve; a two-part question ("who is ... and what ...") gets a search for its first part too."""
    full = retrieve(query)
    first = _SECOND_PART.split(query, maxsplit=1)
    if len(first) < 2 or min(len(p.split()) for p in first) < 3:
        return full
    merged, seen = [], set()
    for chunk in [c for pair in zip_longest(retrieve(first[0])[:4], full[:5]) for c in pair if c]:
        key = (chunk.page_num, chunk.text)
        if key not in seen:
            seen.add(key)
            merged.append(chunk)
    return merged


# ---------------------------------------------------------------------------
# Answering
# ---------------------------------------------------------------------------

_NUMBERS = r"\d+(?:\s*(?:,|and|&)\s*\d+)*"
_TIDY = [
    # 【Passage 1†p. 197】 -> (Passage 1†p. 197), and 【Passage 4】 -> nothing
    (re.compile(r"\s*【([^】]*)】"), lambda m: f" ({m[1].strip()})" if _PAGE.search(m[1]) else ""),
    (re.compile(rf"\s*[(\[](?:see\s+)?passages?\s*{_NUMBERS}[)\]]", re.I), ""),
    # (Passage 1†p. 197) and (1†p. 197) -> (p. 197)
    (re.compile(rf"\b(?:passages?\s*{_NUMBERS}\s*[†|,:;]?|\d+\s*†)\s*(?=p(?:p|ages?|g)?\.?\s*\d)", re.I), ""),
    (re.compile(r"\b(p\.\s*\d+)(?:\s*[;,]\s*\1\b)+"), r"\1"),             # (p. 20; p. 20) -> (p. 20)
    (re.compile(r"[ \t]*<br\s*/?>[ \t]*(?:•[ \t]*)?(?=[^ \t•])", re.I), ", "),
]
_UNFINISHED = re.compile(r"[(\[【][^)\]】]{0,120}$|<[br\s/]{0,5}>?[ \t]*•?[ \t]*$", re.I)


def clean_markers(tokens: Iterator[str]) -> Iterator[str]:
    """Tidy what the model writes while it streams: only (p. 197) style citations, no HTML line breaks."""
    held = ""
    for token in tokens:
        held += token
        for pattern, replacement in _TIDY:
            held = pattern.sub(replacement, held)
        # Keep back an unfinished tag or bracket, and spaces that may turn out to precede one
        unfinished = _UNFINISHED.search(held)
        cut = len(held[:unfinished.start() if unfinished else len(held)].rstrip())
        if cut:
            yield held[:cut]
            held = held[cut:]
    if held:
        yield held


@dataclass
class Answer:
    question: str
    search_query: str = ""
    sources: List[RetrievedChunk] = field(default_factory=list)
    model: str = ""
    error: bool = False
    _fixed: Optional[str] = None
    _messages: List[dict] = field(default_factory=list)

    def stream(self) -> Iterator[str]:
        return clean_markers(self._stream())

    def _stream(self) -> Iterator[str]:
        if self._fixed is not None:
            yield self._fixed
            return
        reason = "The answer service is unavailable right now. Please try again in a moment."
        for model in GROQ_MODELS:
            started, text = False, ""
            try:
                events = get_client().chat.completions.create(
                    model=model, messages=self._messages, temperature=TEMPERATURE,
                    max_completion_tokens=MAX_TOKENS, stream=True, **_options(model))
                finish = None
                for event in events:
                    if not event.choices:
                        continue
                    finish = event.choices[0].finish_reason or finish
                    token = event.choices[0].delta.content
                    if token:
                        started, self.model = True, model
                        text += token
                        yield token
                if started:
                    if NOT_FOUND not in text and not cited_sources(text, self.sources):
                        logger.warning("%s cited no page", model)
                        pages = sorted({s.page_num for s in self.sources})
                        yield f"\n\n*Prospectus pages searched for this answer: {', '.join(f'p. {p}' for p in pages)}*"
                    if finish == "length":
                        yield "\n\n*(Answer shortened. Ask about one part for more detail.)*"
                    return
                logger.warning("%s returned an empty answer", model)
            except groq.AuthenticationError as exc:
                self.error = True
                raise ConfigError("Groq rejected the API key. Create a new one at console.groq.com/keys "
                                  "and put it in the .env file.") from exc
            except groq.RateLimitError:
                logger.warning("%s is rate-limited", model)
                reason = "I'm getting a lot of questions right now. Please wait about a minute and try again."
            except groq.APIConnectionError as exc:
                logger.warning("Connection problem with %s: %s", model, type(exc).__name__)
                reason = "I couldn't reach the answer service. Please check the internet connection and try again."
            except groq.APIError as exc:            # includes 404: model retired
                logger.error("%s failed: %s", model, exc)
            if started:
                self.error = True
                yield "\n\n*(The connection dropped before the answer finished. Please ask again.)*"
                return
        self.error = True
        yield f"⚠️ {reason}"


def answer(question: str, history: Optional[List[dict]] = None) -> Answer:
    """Prepare the answer to `question`; iterate over .stream() to get the text."""
    question = question.strip()[:MAX_QUESTION_CHARS]
    for pattern, reply in _SMALL_TALK:
        if pattern.match(question):
            return Answer(question, _fixed=reply)

    history = history or []
    search_query = standalone_question(question, history)
    chunks = find_passages(search_query)
    if not chunks:
        return Answer(question, search_query, _fixed=NOT_FOUND)

    asked = question if search_query == question else f"{question}\n(meaning: {search_query})"
    if _urdu(question):         # the passages and the translation are English, which pulls the reply into English
        asked += f"\n(Write the reply in {_urdu(question)}.)"
    messages = [{"role": "system", "content": system_prompt()}, *_trim(history),
                {"role": "user", "content": build_user_prompt(chunks, asked)}]
    return Answer(question, search_query, chunks, _messages=messages)


_PAGE = re.compile(r"\bp(?:p|ages?|g)?\.?\s*(\d{1,3}(?:\s*(?:,|and|&|[-–])\s*(?:p\.?\s*)?\d{1,3})*)", re.I)


def cited_sources(text: str, sources: List[RetrievedChunk]) -> List[RetrievedChunk]:
    """The retrieved passages whose page the answer actually cites."""
    if NOT_FOUND in text:
        return []
    pages = {int(n) for group in _PAGE.findall(text) for n in re.findall(r"\d{1,3}", group)}
    return [s for s in sources if s.page_num in pages]
