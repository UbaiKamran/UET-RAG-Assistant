# UET Guidance: Prospectus RAG Chatbot

Answers questions about UET admissions, merit, fees, seats, departments, faculty and courses, using only the
official **Undergraduate Prospectus, Fall 2026**, with a page number for every fact.

## Live demo

https://uet-rag-assistant.streamlit.app/

## Quick start (Windows)

1. Put your Groq key in `.env` (get one at [console.groq.com/keys](https://console.groq.com/keys)):
   ```
   GROQ_API_KEY=gsk_...
   ```
2. Double-click **`run.bat`**. It builds the index if needed and opens `http://localhost:8501`.

### Setting up on a new machine

```powershell
python -m venv venv313
.\venv313\Scripts\python.exe -m pip install -r requirements.txt
.\venv313\Scripts\python.exe scripts\build_index.py      # needs prospectus.pdf in this folder
.\venv313\Scripts\python.exe -m streamlit run app\main.py
```

The first run downloads two small models (about 220 MB). Embedding the prospectus from scratch takes about
5 minutes; later rebuilds take 1-2 minutes because unchanged passages are reused.

## How it works

```
prospectus.pdf + data/page_overrides/
   -> pdf_parser   headings from font sizes, tables, one block per semester
   -> chunker      passages labelled  campus > department > program > section
   -> embedder     BAAI/bge-small-en-v1.5 (local)  ->  ChromaDB

question
   -> follow-ups and Roman Urdu are rewritten as a full English question
   -> vector search + BM25 keyword search -> merged -> re-ranked by a cross-encoder
   -> Groq LLM answers from the top passages, citing pages
```

| Path | Purpose |
|---|---|
| `config.py` | Every setting: models, chunk sizes, number of passages |
| `ingestion/` | PDF parsing and chunking |
| `retrieval/` | Embeddings, ChromaDB, hybrid search |
| `app/` | Prompts, answer generation, Streamlit UI (`main.py`), its look (`ui.py`, `style.css`) |
| `data/page_overrides/` | Hand-checked text for pages 8, 9, 13, 14, 248 |
| `scripts/build_index.py` | Builds the index (`--dry-run` shows statistics only) |
| `eval/` | 64 test questions and the retrieval score |
| `tests/` | Offline unit tests |
| `logs/feedback.jsonl` | Thumbs up/down with the question, answer and pages |

## Deploying for free (no card)

[Streamlit Community Cloud](https://share.streamlit.io) runs this app from a GitHub repository.

1. Put this folder in a GitHub repository. `.gitignore` already leaves out `.env`, the PDF and the virtual
   environment. `data/chroma_db/` must be included.
2. Sign in at share.streamlit.io with GitHub, then **Create app** and choose the repository, with
   `app/main.py` as the main file.
3. Open **Advanced settings**: choose Python **3.13** and paste this into **Secrets**:
   ```
   GROQ_API_KEY = "gsk_..."
   ```
4. Deploy. The first start takes several minutes.

The app sleeps after 12 hours without visitors; the next visitor wakes it with a button. `logs/feedback.jsonl`
is erased whenever the hosted app restarts. All visitors share your Groq quota.

## Updating to a new prospectus

1. Replace `prospectus.pdf`.
2. **Delete or rewrite the files in `data/page_overrides/`.** `page_013.md` replaces page 13 whatever the PDF
   says, so old files would keep serving old dates. Pages 13, 14 and 248 are pictures, which is why they were typed out.
3. Check the seat-table column names in `_SEATS_HEADER` (`ingestion/pdf_parser.py`) and the page to skip in
   `_SKIP_PAGES` (`ingestion/chunker.py`).
4. Update the year in `app/prompts.py` and `app/ui.py`, `PROSPECTUS_PAGES` and `PROSPECTUS_SECTIONS` in
   `config.py`, and the example questions with their pages in `app/ui.py`.
5. Run `scripts/build_index.py`, then update `eval/*.json` and run the checks below.

## Checking quality

```powershell
.\venv313\Scripts\python.exe -m unittest discover tests   # code
.\venv313\Scripts\python.exe eval\check_truth.py          # are the expected answers in the PDF?
.\venv313\Scripts\python.exe eval\run_retrieval.py        # is the right passage found?
```

| Right passage reaches the LLM | Original | Now |
|---|---|---|
| Tuning questions (44) | 27 | 44 |
| Held-out questions (20) | 11 | 19 |

These score retrieval only, not the wording of the final answer.

## Troubleshooting

- **"Model does not exist" / answers stop working**: Groq retires models. Pick a current one from
  [console.groq.com/docs/models](https://console.groq.com/docs/models) and edit `GROQ_MODELS` in `config.py`.
- **"Please wait about a minute"**: the free Groq tier limits tokens per minute. Both models share the load; a
  busy public site needs a paid tier.
- **`streamlit` command fails**: the virtual environment was moved from another folder. Use `run.bat` or
  `python -m streamlit`, or recreate the environment.
- **Port in use**: add `--server.port 8502`.
- **Open it from another device**: `run.bat` only accepts connections from this PC. Remove `--server.address localhost` to
  share it on your network (visitors then use your Groq quota).
