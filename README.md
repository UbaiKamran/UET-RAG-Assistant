<div align="center">

# UET Guidance

**Ask the UET Lahore prospectus anything. Get an answer with the page number.**

[![Live demo](https://img.shields.io/badge/Live_demo-open_app-FF4B4B?logo=streamlit&logoColor=white)](https://uet-rag-assistant.streamlit.app/)
![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector_store-ChromaDB-1b4fa8)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)

<a href="https://uet-rag-assistant.streamlit.app/"><img src="docs/images/home.png" alt="UET Guidance home screen with a page-number ruler, a question box and example questions" width="760"></a>

</div>

UET's Undergraduate Prospectus for Fall 2026 is 251 pages long. This RAG chatbot finds the right page for you and
answers questions about admissions, merit, fees, seats, departments, faculty and courses, using only what the
prospectus says.

> A student-made project, not an official UET website. Confirm fees and dates at
> [admission.uet.edu.pk](https://admission.uet.edu.pk).

## Features

- **Page citations.** Answers cite their pages, and you can open the exact passages behind them.
- **English, Urdu and Roman Urdu.** Ask in any of the three and the reply comes back the same way.
- **Follow-up questions.** "What about KSK?" works, because it is rewritten as a full question before searching.
- **Knows the five campuses.** Lahore, KSK, Faisalabad, Gujranwala (RCET) and Narowal are kept apart.
- **Told not to guess.** If the prospectus doesn't cover something, the bot is instructed to say so.
- **Model fallback.** If one Groq model is retired or rate-limited, the next one takes over.

<div align="center">
<img src="docs/images/answer.png" alt="A Roman Urdu question about Computer Science seats in Faisalabad, answered with a citation to page 241" width="760">
<br><sub>A Roman Urdu question on the live app. The red mark shows where page 241 sits in the prospectus.</sub>
</div>

## How it works

```mermaid
flowchart TB
    subgraph Index["1. Build the index (once)"]
        direction LR
        A[Prospectus PDF] --> B[Parse headings<br>and tables] --> C[Chunk by campus<br>and section] --> D[(ChromaDB)]
    end
    subgraph Answer["2. Answer a question"]
        direction LR
        Q[Rewrite Urdu<br>and follow-ups] --> S[Vector search<br>+ BM25] --> T[Re-rank] --> L[Groq LLM]
    end
    Index --> Answer
    Answer --> Z([Reply in the student's language,<br>with page numbers])
```

| Part | Used here |
|---|---|
| Parsing | PyMuPDF, plus hand-checked text for five difficult pages |
| Embeddings | `BAAI/bge-small-en-v1.5`, running locally |
| Search | ChromaDB and BM25, merged with reciprocal rank fusion |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Answers | `openai/gpt-oss-120b` on Groq, with `gpt-oss-20b` as backup |
| Interface | Streamlit with custom CSS |

## Results

How often the right passage reaches the LLM, before and after the retrieval rebuild:

| Question set | Before | After |
|---|---|---|
| Tuning (44 questions) | 27 | **44** |
| Held-out (20 questions) | 11 | **19** |

This measures retrieval only, not the wording of the final answer.

## Run it locally

You need Python 3.13 and a free [Groq API key](https://console.groq.com/keys). The search index is already in the
repository, so you don't need the PDF.

```powershell
git clone https://github.com/UbaiKamran/UET-RAG-Assistant.git
cd UET-RAG-Assistant
python -m venv venv313
.\venv313\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env      # then put your Groq key in .env
.\venv313\Scripts\python.exe -m streamlit run app\main.py
```

Open `http://localhost:8501`. The first run downloads two small models (about 220 MB). After setup, you can
double-click `run.bat` instead. On macOS or Linux, use `venv313/bin/python` and `cp`.

## Project structure

```
app/          Streamlit UI, prompts, answer generation
retrieval/    embeddings, ChromaDB, hybrid search
ingestion/    PDF parsing and chunking
data/         search index and hand-checked pages
eval/         64 test questions and the retrieval score
tests/        offline unit tests
scripts/      build_index.py
config.py     every setting in one place
```

Run the checks with:

```powershell
.\venv313\Scripts\python.exe -m unittest discover tests   # code
.\venv313\Scripts\python.exe eval\run_retrieval.py        # is the right passage found?
.\venv313\Scripts\python.exe eval\check_truth.py          # expected answers vs. the PDF (needs prospectus.pdf)
```

## Maintenance

<details>
<summary><b>Deploy your own copy for free</b></summary>

1. Fork this repository and keep `data/chroma_db/` in it.
2. On [share.streamlit.io](https://share.streamlit.io), choose **Create app** and set `app/main.py` as the main file.
3. In **Advanced settings**, pick Python **3.13** and add this under **Secrets**:
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
4. Deploy. The first start takes several minutes.

The app sleeps after 12 hours without visitors, and `logs/feedback.jsonl` is erased when it restarts. All visitors
share your Groq quota.

</details>

<details>
<summary><b>Update to a new prospectus</b></summary>

1. Put the new `prospectus.pdf` in the project folder.
2. **Delete or rewrite the files in `data/page_overrides/`.** They replace pages 8, 9, 13, 14 and 248 whatever the PDF
   says, so old files would keep serving old dates.
3. Check `_SEATS_HEADER` in `ingestion/pdf_parser.py` and `_SKIP_PAGES` in `ingestion/chunker.py`.
4. Update the year in `app/prompts.py` and `app/ui.py`, the example questions in `app/ui.py`, and
   `PROSPECTUS_PAGES` and `PROSPECTUS_SECTIONS` in `config.py`.
5. Run `scripts/build_index.py` (`--dry-run` only shows statistics), update `eval/*.json`, then run the checks above.

</details>

<details>
<summary><b>Troubleshooting</b></summary>

- **"Model does not exist" or answers stop working:** Groq retires models. Pick a
  [current one](https://console.groq.com/docs/models) and edit `GROQ_MODELS` in `config.py`.
- **"Please wait about a minute":** the free Groq tier limits tokens per minute. A busy site needs a paid tier.
- **`streamlit` command fails:** the virtual environment was moved. Use `python -m streamlit` or recreate it.
- **Port in use:** add `--server.port 8502`.
- **Open it from another device:** remove `--server.address localhost` from `run.bat`.

</details>

---

Built by **Ubai Kamran** ([@UbaiKamran](https://github.com/UbaiKamran)), BS Artificial Intelligence, UET Lahore.
