"""app/main.py - Streamlit chat UI.   Run:  streamlit run app/main.py"""

import json
import logging
import sys
import uuid
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import ui  # noqa: E402
from config import FEEDBACK_LOG, MAX_QUESTION_CHARS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("app")

st.set_page_config(page_title="UET Guidance", page_icon="🎓")


@st.cache_resource
def server_state() -> dict:
    return {"ready": False}         # shared by every visitor


def code_version() -> int:
    """Changes when the code is updated, so a push to the hosted app replaces the engine kept in memory."""
    root = Path(__file__).resolve().parent.parent
    files = [root / "config.py", *(root / "app").glob("*.py"), *(root / "retrieval").glob("*.py")]
    return max(f.stat().st_mtime_ns for f in files)


@st.cache_resource(show_spinner=False, max_entries=1)
def load_engine(version: int):
    """Load models and index once per server and code version, not once per visitor."""
    for name in [m for m in sys.modules if m.split(".")[0] in ("app", "config", "retrieval")]:
        del sys.modules[name]               # otherwise Python hands back the code from before the update
    st.secrets.load_if_toml_exists()        # when hosted, the Groq key comes from Streamlit's secrets
    from app import rag_chain
    from retrieval.retriever import warm_up
    rag_chain.get_client()
    logger.info("Ready: %d passages", warm_up())
    server_state()["ready"] = True
    return rag_chain


def save_feedback(msg: dict, key: str) -> None:
    value = st.session_state.get(key)
    if value is None:
        return
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "message_id": msg["id"], "value": value,                # 1 = helpful, 0 = not helpful
        "question": msg.get("question"), "search_query": msg.get("search_query"),
        "answer": msg["content"], "pages": [s["page"] for s in msg.get("sources", [])], "model": msg.get("model"),
    }
    FEEDBACK_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(FEEDBACK_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def show_extras(msg: dict, fresh: bool) -> None:
    """Cited pages, their passages and feedback under an assistant message."""
    if msg.get("sources"):
        pages = sorted({s["page"] for s in msg["sources"]})
        st.html(ui.cited_pages(pages, fresh))
        with st.expander(f"Read what the prospectus says on {ui.page_list(pages)}"):
            for s in msg["sources"]:
                st.markdown(f"**Page {s['page']}**: {s['context']}")
                st.text(s["text"])
    if msg.get("question") and not msg.get("error"):
        key = f"fb_{msg['id']}"
        st.feedback("thumbs", key=key, on_change=save_feedback, args=(msg, key))


# ---------------------------------------------------------------------------
st.html(ui.CSS_FILE)
history = st.session_state.setdefault("history", [])

with st.container(horizontal=True, vertical_alignment="center"):
    st.html(ui.header())
    if history and st.button("New chat"):
        history.clear()
        st.rerun()

opening = st.empty()                # headline and examples, until the first question
if not history:
    with opening.container():
        st.html(ui.hero())
        ask = st.container()
        examples = st.container(key="examples")

notice = st.empty()
try:
    if not server_state()["ready"]:
        notice.html(ui.loading())
    engine = load_engine(code_version())
    notice.empty()
except Exception as exc:
    logger.exception("Startup failed")
    notice.error(f"The app could not start: {exc}")
    st.stop()

for n, message in enumerate(history, 1):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_extras(message, fresh=n == len(history))

PROMPT = "Ask about admissions, fees, courses..."
if history:
    question = st.chat_input(PROMPT, max_chars=MAX_QUESTION_CHARS)
else:       # in the page, not pinned: a pinned input makes Streamlit scroll past the headline
    question = ask.chat_input(PROMPT, max_chars=MAX_QUESTION_CHARS, key="first_question")
    for i, (example, _) in enumerate(ui.EXAMPLES):
        if examples.button(example, key=f"example_{i}", width="stretch"):
            question = example

if question and question.strip():
    opening.empty()
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        reply = None
        progress = st.empty()
        progress.html(ui.searching())
        try:
            reply = engine.answer(question, history)
            stream = reply.stream()
            first = next(stream, "")        # keep the progress scale until the answer starts
            progress.empty()
            text = st.write_stream(chain([first], stream))
        except Exception as exc:
            logger.exception("Could not answer")
            progress.empty()
            is_config = isinstance(exc, engine.ConfigError)
            text = f"⚠️ {exc}" if is_config else "⚠️ Something went wrong. Please try again."
            st.markdown(text)
    failed = reply is None or reply.error or text.startswith("⚠️")
    sources = [] if failed else engine.cited_sources(text, reply.sources)
    history.append({"role": "user", "content": question, "error": failed})
    history.append({
        "role": "assistant", "id": uuid.uuid4().hex, "content": text, "error": failed,
        "question": reply.question if reply and reply.sources else None,
        "search_query": reply.search_query if reply else None, "model": reply.model if reply else None,
        "sources": [{"page": s.page_num, "context": s.context, "text": s.text} for s in sources],
    })
    st.rerun()

st.html(ui.footer())
