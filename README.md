# Verity: Fact-Checking AI Output

CSYE 7380 Final Project

Verity checks which statements in an AI-generated text are backed by evidence and which are made up. It splits the text into individual factual statements (claims), finds evidence for each one, either on the web or in a document you upload, decides whether the evidence supports it, contradicts it or is not enough to tell, and writes a correction for every claim that is wrong.

For example, given "Python was first released in 1999 by Guido van Rossum.", Verity finds sources such as Wikipedia, marks the sentence as contradicted (the actual year is 1991), and suggests "Python was first released in 1991 by Guido van Rossum."

## Contents

1. [Quick start](#1-quick-start)
2. [Using Verity](#2-using-verity)
3. [How it works](#3-how-it-works)
4. [Code structure](#4-code-structure)
5. [Database](#5-database)
6. [API](#6-api)
7. [Configuration](#7-configuration)
8. [Training and evaluating the MLP](#8-training-and-evaluating-the-mlp)
9. [Common problems](#9-common-problems)
10. [Team conventions](#10-team-conventions)
11. [Known limitations](#11-known-limitations)

---

## 1. Quick start

The commands below are for Windows PowerShell and run from the repository root. A first full setup takes about 30 minutes, mostly spent downloading packages and models.

### 1.1 Prerequisites

- **Python 3.10 or later**: `models.py` uses type syntax introduced in 3.10.
- **MySQL 8**: download "MySQL Installer for Windows" from the MySQL website and install the Server (MySQL Workbench is handy for browsing data). Keep port 3306 and let the service start automatically.
- **An OpenAI API key**: create one in the OpenAI dashboard. Setting a monthly spending limit is a good idea.

### 1.2 Install the dependencies

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # if scripts are blocked, first run: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
```

If you have an NVIDIA GPU, switch to the GPU build of PyTorch; verification gets about twice as fast. See [9.7](#97-using-a-gpu).

### 1.3 Set the API key and the database

```powershell
setx OPENAI_API_KEY "sk-your-key"
```

`setx` only applies to terminals opened afterwards. **In VS Code, close the whole application and reopen it**; a new terminal tab is not enough.

Then open `practice/database.py` and change the connection string to your local MySQL user, password and database name:

```python
DATABASE_URL = "mysql+pymysql://root:your-password@localhost:3306/ai_auditing_system"
```

The database does not need to exist yet; the next step creates it.

### 1.4 Create the database and tables

```powershell
python scripts\setup_db.py
```

This creates the database and every table, then applies all migrations in `migrations/`. It is safe to run again.

### 1.5 Check your setup

```powershell
python scripts\check_setup.py
```

This checks Python, the packages, the API key, the GPU, the database, the MLP model and the web page one by one, and tells you how to fix anything that fails. Continue once every line shows `[OK]` or `[--]` (optional).

### 1.6 Start the server

```powershell
uvicorn backend.main:app --reload
```

Then open **http://127.0.0.1:8000/app/verity.html** in your browser. The interactive API page is at http://127.0.0.1:8000/docs.

The first check downloads the NLI model (about 1.4 GB), and the first document upload downloads the retrieval models (about 200 MB). Both are cached afterwards.

### 1.7 Run the end-to-end test

Keep the server running and open a second terminal (activate `.venv` there too):

```powershell
python scripts\smoke_test.py
```

It uploads the sample annual report, checks a text with one planted error against it, and compares the verdicts with the known answers. `All verdicts as expected.` means the whole system works.

---

## 2. Using Verity

### 2.1 The web page

**Check text**: paste a text and choose what to check it against.

- **The web**: each claim is searched on the web. Works for any topic; four claims take about 30 seconds.
- **The selected document**: only your uploaded document counts as evidence. Use it to check whether an AI answer is faithful to a source. Much faster than the web.

**Ask a document**: ask a question about an uploaded document. Verity writes an answer and then checks it automatically.

- **Answer from the document**: RAG mode. Relevant passages are retrieved from the document and the answer is written from them. It should pass the check almost entirely.
- **Answer with two planted errors**: a correct answer is written first, then two facts in it are changed, and the changes are listed (click "Show the planted errors"). Use it in demos to show that the system catches errors.

**Reading the results**: green means the evidence supports the sentence; red with a wavy underline means the evidence contradicts it, and the red handwritten note is the correction; yellow with a dotted underline means there is not enough evidence. Click any highlighted sentence to see the verdict, its confidence, the reasoning and the original evidence on the right. Expand a source to see its signals, such as the NLI scores.

**Let the agent search again when the evidence is weak**: with this box ticked, a claim whose first search does not settle it can be searched again with a sharper query (see [3.5](#35-re-retrieval-agent-langgraph)). The evidence panel then lists what the agent did: each search, each verdict, and why it searched again or stopped. Checks take longer, since some claims are searched twice.

The confidence means different things depending on what decided the verdict:

| Panel says | Where the confidence comes from |
| --- | --- |
| decided by the verification model | The MLP's probability, calibrated with temperature scaling |
| reviewed by the LLM | The LLM's own certainty, mapped to fixed values: high 90%, medium 70%, low 50% |
| decided by fallback rules | An estimate from the hand-written rules, based on the NLI scores |

### 2.2 Sample data

`samples/` holds the annual report of a **fictional** company, Lumora Robotics, with matching test cases. Every figure in it is invented, so the right answer to every check is known. `samples/Lumora_test_cases.md` lists the key facts, questions to ask, and four texts with different kinds of planted errors and their expected results.

---

## 3. How it works

### 3.1 Pipeline

```mermaid
flowchart TD
    A[Input text] --> B["1. Extract claims<br/>LLM"]
    B --> C{Evidence source}
    C -->|Web| D["2a. Web search<br/>LLM + web search"]
    C -->|Document| E["2b. Document retrieval<br/>embedding search + cross-encoder re-ranking"]
    D --> F["3. Verification signals<br/>source re-fetch, NLI, number checks"]
    E --> F
    F --> G["4. Verdict<br/>MLP"]
    G -->|confident| I[Save to database]
    G -->|unsure, or contradicted| H["5. Review and correction<br/>LLM, original passages only"]
    H --> I
    I --> J[Web page]
```

Claims are independent of each other, so steps 2 to 5 run **in parallel** for all claims in a text.

### 3.2 What each step does

**1. Extract claims** (`ai_output_claims.py`, `claims_Process.py`)
An LLM splits the text into statements that each hold one fact and make sense on their own, with pronouns replaced by the names they refer to. Only check-worthy statements are kept: statements about the AI itself, opinions, advice, hypotheticals and formulas are left out. Each claim also records where it sits in the original text, so the web page can highlight it.

**2a. Web search** (`llm_websearch.py`)
An LLM with web search returns up to three sources per claim, each with a **verbatim quote** from the page and the LLM's own judgment.

**2b. Document retrieval** (`doc_store.py`)
Uploaded documents are split into passages of about 700 characters and embedded. For each claim, cosine similarity first selects the 20 closest passages, then a cross-encoder re-ranks them and keeps the top 3. The cross-encoder reads the claim and the passage together, which is far more precise than comparing two vectors, but too slow to run on every passage, hence two stages.

**3. Verification signals** (`verification_signals.py` and the modules it calls)
- **Source re-fetch** (`source_fetcher.py`): downloads the source page again and checks whether the LLM's quote really appears in it. This breaks the loop of checking AI output with AI-written evidence.
- **NLI** (`nli_verifier.py`): RoBERTa-large-MNLI judges whether a passage entails the claim, contradicts it, or neither. It runs twice per source, once on the LLM's quote and once on the original page text; both results become MLP features, and a disagreement between them is itself a warning sign.
- **Number checks** (`numeric_check.py`): NLI is weak at numbers and often reads "grew 18%" and "grew 12%" as agreement. This rule-based check compares numbers, percentages, years and dates exactly, with unit conversion (million, billion) and rounding tolerance.

**4. Verdict** (`mlp_aggregator.py`)
A small feedforward network combines 14 features (NLI scores, quote fidelity, number checks, the LLM's own judgment and more) into a final verdict with a **calibrated confidence**. No single signal is reliable on its own; the MLP learns how to weigh them. Without a trained model, it falls back to hand-written rules.

**5. Review and correction** (`llm_review.py`)
The LLM is only called when it is worth it: when the MLP's confidence is below 0.7, it re-judges the claim; when a claim is contradicted, it writes the correction. It only sees the original passages from step 3, is told not to use its own knowledge, and is told to treat page content as data rather than instructions, which guards against prompt injection.

### 3.3 Course topics

| Course topic | Use in Verity |
| --- | --- |
| **LLMs** | Extracting claims, searching the web, reviewing and correcting, answering questions about documents |
| **Transformer encoders** | RoBERTa NLI judges support; MiniLM embeddings retrieve document passages; a cross-encoder re-ranks them |
| **Feedforward network** | The MLP verdict model |

### 3.4 Key design decisions

- **Cascade**: cheap specialized models handle most claims and the expensive LLM only the hard ones. The coverage table in `ml/reports/mlp_report.json` shows the trade-off between accuracy and the share of claims sent to the LLM at each threshold.
- **One feature code path for training and serving**: `assemble_signals()` is a pure function used both to build training data and in production, so features cannot drift apart.
- **Failures stay local**: if retrieval, verification or review fails, only that claim is affected, never the whole task.

### 3.5 Re-retrieval agent (LangGraph)

The pipeline above searches once per claim. When that first search finds only tangential pages, or nothing, the claim can only end as "not enough evidence". The optional agent (`verify_agent.py`) lets the system decide for itself whether to search again. It is a LangGraph state graph around the same steps:

```mermaid
flowchart LR
    S([start]) --> R[retrieve]
    R --> V[verify<br/>NLI + MLP]
    V -->|settled| W[review<br/>LLM]
    V -->|unsettled, searches left| F[reflect<br/>LLM]
    V -->|no searches left| W
    F -->|search again with a new query| R
    F -->|stop| W
    W --> E([end])
```

- **Settled** means supported or contradicted with confidence at or above 0.7. "Not enough evidence" is never settled, however confident, because it means the sources found so far do not address the claim.
- **Reflect**: an LLM sees the claim, the evidence so far and the verifier's verdict, and either writes a sharper query (the primary source, the exact figure or date, the official page) or stops because the claim is settled or cannot be checked. A query that repeats an earlier one counts as stopping.
- **Retrieve** skips pages or document passages already found, and **verify** computes signals only for the new evidence, then re-runs the MLP on everything found so far.
- **Cost control**: settled claims never reach the reflection step, and searches are capped (two by default), so they cost exactly what they did without the agent.
- **Unsettled claims always get the LLM review**: a claim still unsettled after the last search goes to the LLM even if the MLP is confident in "not enough evidence", because such a verdict can hide an indirect contradiction (the report says "no new countries in 2026"; the claim says "will enter Japan next year").
- **Trace**: every step is saved in `claim.agent_trace` and shown in the evidence panel.
- If the agent fails, or LangGraph is not installed, the claim falls back to the single-search pipeline.

Turn it on per request with `"agent": true`, with the checkbox on the page, or for every request with `VERITY_AGENT=1`. `python scripts\test_agent.py` tests every branch of the graph offline, with no API key, database or models.

---

## 4. Code structure

```
├── backend/
│   ├── main.py                    FastAPI entry point; serves the web page under /app
│   ├── router/interface.py        every /api endpoint; the background task's overall flow
│   ├── service/                   business logic, see the table below
│   ├── vo/obj.py                  Pydantic request and response objects
│   └── models/verdict_mlp.pt      the trained MLP (committed, ready to use)
├── practice/
│   ├── database.py                database connection string
│   └── models.py                  SQLAlchemy table definitions
├── frontend/verity.html           the web page (one file: HTML, CSS and JS)
├── migrations/                    SQL migrations, applied in order by setup_db.py
├── ml/
│   ├── build_training_data.py     builds the MLP training set from public data
│   ├── generate_real_data.py      generates labelled training data from real pipeline runs
│   ├── train_mlp.py               trains, calibrates and compares against baselines
│   └── reports/mlp_report.json    results of the latest training run
├── scripts/
│   ├── setup_db.py                creates the database and tables, runs migrations
│   ├── check_setup.py             checks your setup
│   ├── smoke_test.py              end-to-end test
│   ├── compare_configs.py         compares configurations on the sample test cases
│   ├── test_agent.py              offline tests for the re-retrieval agent
│   ├── export_features.py         exports real runs for hand labelling
│   └── test_step1.py              unit tests for number checks and NLI
├── samples/                       fictional annual report and test cases
└── docs/                          notes from each development step (this README takes precedence)
```

### 4.1 Files in `backend/service/`

In pipeline order:

| File | Purpose |
| --- | --- |
| `ai_output_claims.py` | Extracts claims with the LLM (the function keeps its original name, `ai`) |
| `claims_Process.py` | Saves claims and works out their position in the text |
| `evidence_search.py` | **Orchestration**: runs retrieval, verification and review for every claim in parallel, then writes all results to the database |
| `evidence_sources.py` | One interface to the web search and the document retrieval, with optional query and already-seen sources |
| `verify_agent.py` | The LangGraph re-retrieval agent (section 3.5) |
| `llm_websearch.py` | Web search for evidence |
| `doc_parsing.py` | Turns PDF, TXT, MD and DOCX files into page-by-page text |
| `doc_store.py` | Splits and embeds documents; two-stage retrieval |
| `verification_signals.py` | Computes the signals and features and calls the MLP for a verdict |
| `source_fetcher.py` | Downloads source pages (PDFs included) and locates the LLM's quote in them |
| `nli_verifier.py` | The NLI model |
| `numeric_check.py` | Checks numbers, percentages, years and dates |
| `mlp_aggregator.py` | MLP definition and inference |
| `llm_review.py` | LLM review and correction |
| `rag_answer.py` | The three modes for answering questions about a document |
| `llm_config.py` | Shared settings for every LLM call (reasoning effort) |
| `verify_types.py` | Shared labels, feature names and data types |
| `text_utils.py` | Sentence splitting, sliding windows, locating sentences in the text |
| `insert_database_taskid.py`, `get_text_by_id.py`, `insert_claims_verdict.py`, `update_task_status.py` | Original database helpers: create a task, read its text, save verdicts, mark it complete |

Every file starts with a short description of why it exists, how it works and what can be configured. Reading that first is the quickest way into the code.

### 4.2 Suggested reading order

1. `process_verification()` in `backend/router/interface.py`: every step a task goes through.
2. `_check_claim()` in `backend/service/evidence_search.py`: everything that happens to one claim.
3. `backend/service/verification_signals.py`: how signals are computed, how features are assembled, and where the MLP comes in.
4. Then any of the model modules.

---

## 5. Database

| Table | Holds | Main columns |
| --- | --- | --- |
| `verification_task` | One check | `original_text`, `status` (pending, completed or failed), `document_id`, `summary` |
| `claim` | Each claim in a task | `verdict`, `confidence_score`, `verify_method`, `mlp_verdict`, `explanation`, `correction`, `start_offset`, `end_offset`, `features`, `agent_trace`, `searches` |
| `evidence` | Each claim's evidence | `source_title`, `source_url`, `evidence_text`, `relation`, `llm_relation`, `source_passage`, `quote_match`, the three NLI probabilities, `numeric_status`, `chunk_id`, `page` |
| `document` | Uploaded documents | `filename`, `n_pages`, `n_chunks`, `embed_model` |
| `document_chunk` | Document passages | `text`, `page`, `embedding` (a float32 vector) |

Values of `verify_method`: `mlp` (decided by the MLP), `llm_review` (decided by the LLM after review), `rules` (decided by the rules because no MLP is available), `no_evidence` (no evidence found), `llm` (the verification layer failed, so the search LLM's own judgment is used).

To change the schema, edit the model in `practice/models.py` and add a numbered SQL file to `migrations/` (for example `004_something.sql`). Teammates then run `setup_db.py` after pulling.

---

## 6. API

Full request and response formats are at http://127.0.0.1:8000/docs, where you can also try every endpoint.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/verify` | Submits a text to check and returns a `task_id`. With the optional `document_id`, the document is used as evidence; with `"agent": true`, the re-retrieval agent runs |
| `GET /api/verify/{task_id}` | Returns the task. Once complete, it includes each claim's verdict, confidence, correction and position in the text |
| `GET /api/claims/{claim_id}` | One claim in detail, with all its evidence and signals |
| `GET /api/history` | Past tasks |
| `POST /api/documents` | Uploads a document (PDF, TXT, MD or DOCX, up to 20 MB) |
| `GET /api/documents` | Uploaded documents |
| `POST /api/ask` | Asks a document a question and checks the answer; `mode` is `rag`, `perturbed` or `closed_book`; `agent` as above |

---

## 7. Configuration

All settings are environment variables with defaults. To change one for a single session, set it before starting the server, for example `$env:REVIEW_THRESHOLD="0.6"`. It then applies to that terminal only, until you remove it or close the terminal.

| Variable | Default | Effect |
| --- | --- | --- |
| `OPENAI_API_KEY` | none | Required |
| `REVIEW_THRESHOLD` | `0.7` | Claims below this MLP confidence go to the LLM for review. Lower is faster and cheaper; higher is more accurate |
| `REVIEW_ENABLED` | `1` | `0` turns off the LLM review, for comparisons |
| `VERDICT_BACKEND` | `auto` | `rules` forces the hand-written rules, for comparisons |
| `VERIFY_WORKERS` | `4` | Claims checked at the same time |
| `LLM_REASONING_EFFORT` | `low` | Reasoning effort for LLM calls; empty means the model's default |
| `MAX_EVIDENCE` | `3` | Sources per claim in web mode |
| `MAX_DOC_EVIDENCE` | `3` | Passages per claim in document mode |
| `CLAIM_MODEL`, `EVIDENCE_MODEL`, `REVIEW_MODEL`, `ANSWER_MODEL` | `gpt-5-mini` | The LLM used at each step |
| `NLI_MODEL_NAME` | `roberta-large-mnli` | Changing it requires retraining the MLP |
| `EMBEDDING_MODEL`, `RERANK_MODEL` | MiniLM models | Changing them requires uploading documents again |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |
| `VERITY_AGENT` | `0` | `1` turns the re-retrieval agent on for requests that don't set `agent` |
| `AGENT_MAX_SEARCHES` | `2` | Searches per claim with the agent, the first included |
| `AGENT_THRESHOLD` | `REVIEW_THRESHOLD` | Confidence at which a supported or contradicted verdict counts as settled |
| `AGENT_MODEL` | `gpt-5-mini` | The LLM that decides whether to search again |

---

## 8. Training and evaluating the MLP

A trained model is included, so **normal use needs no training**. Retrain when you change the features (`FEATURE_NAMES` in `verify_types.py`), switch the NLI model, or add new labelled data.

### 8.1 Training on public data

```powershell
python ml\build_training_data.py --n 6000     # build the training set: about 30 min on CPU, a few on a GPU
python ml\train_mlp.py                         # train and print the comparison
```

The training data comes from VitaminC, a dataset of Wikipedia claims and evidence in which many pairs differ by a single number or date. Conditions a static dataset lacks, such as failed page downloads, invented quotes and document mode, are simulated; `build_training_data.py` explains how at the top.

Training ends with two tables: the MLP's accuracy next to three baselines (rules, NLI only, LLM only), and, for each confidence threshold, the share of claims the MLP decides itself, its accuracy on them, and the share sent to the LLM.

### 8.2 Generating labelled real data

Synthetic results are optimistic. `generate_real_data.py` creates labelled examples from real runs of the pipeline, with no hand labelling: claims from RAG answers are labelled supported; claims holding a fact changed by the perturbed mode are labelled contradicted; claims from added sentences about topics the document never mentions are labelled neutral.

```powershell
$env:REVIEW_ENABLED="0"; uvicorn backend.main:app      # the review does not affect features; turning it off saves money
python ml\generate_real_data.py --document-id 2 --questions 20
python ml\train_mlp.py --extra-csv ml\data\generated_real.csv
```

**Generate training data from a different document than the one you evaluate on.** For example, generate from a real 10-K and evaluate on the Lumora sample report. The labels come from rules, so a few will be wrong: read the sample the script prints before training. Afterwards, restart the server in a **new terminal** so `REVIEW_ENABLED` is back to its default.

### 8.3 Comparing configurations

`compare_configs.py` checks the four Lumora test texts, whose answers are known, under one configuration at a time. Restart the server between runs:

```powershell
uvicorn backend.main:app
python scripts\compare_configs.py --label full

$env:REVIEW_ENABLED="0"; uvicorn backend.main:app
python scripts\compare_configs.py --label no_review

$env:VERDICT_BACKEND="rules"; $env:REVIEW_ENABLED="0"; uvicorn backend.main:app
python scripts\compare_configs.py --label rules_only

# in a new terminal, with default settings: the agent is switched on per request
uvicorn backend.main:app
python scripts\compare_configs.py --label agent --agent

python scripts\compare_configs.py --summarize
```

The summary lists accuracy, LLM reviews, evidence searches and time per text for each configuration. The test set is small (about 11 claims), so treat differences of one or two claims as noise.

### 8.4 Hand labelling

```powershell
python scripts\export_features.py              # export the claims the system has checked
```

Open `ml/data/real_to_label.csv` and fill in the `label` column (`supports` if the claim is true, `contradicts` if false, `neutral` if it cannot be decided), then save it as `ml/data/labeled_real.csv`. **In Excel, save as "CSV UTF-8".** Then:

```powershell
python ml\train_mlp.py --extra-csv ml\data\labeled_real.csv
```

The "real pipeline output" section of the results is the evaluation on real data; its `llm_only` row is the original LLM-only approach, for direct comparison with the MLP.

---

## 9. Common problems

### 9.1 `Missing credentials ... OPENAI_API_KEY` at start-up

The terminal cannot see the key. Check with `echo $env:OPENAI_API_KEY`. After `setx`, close and reopen VS Code entirely. As a quick fix, run `$env:OPENAI_API_KEY="sk-..."` in the current terminal, then start the server.

### 9.2 `Can't connect to MySQL server` or "the target machine actively refused it"

MySQL is not running or not installed. Run `Get-Service *mysql*`: if the service is Stopped, start it from an administrator PowerShell with `Start-Service MySQL80` (use the name listed); if nothing is listed, MySQL is not installed.

### 9.3 `mysql` is not recognized, or PowerShell rejects `<`

You don't need the mysql command line: every database step goes through `python scripts\setup_db.py`.

### 9.4 A task stays pending

- The first check downloads models and can take a few minutes; see whether the terminal is still printing.
- In `--reload` mode, editing a `.py` file while a task runs restarts the server and kills the task, which then stays pending forever. Submit it again.
- A task that fails shows `failed`, and the terminal prints `Verification task N failed` with the details.

### 9.5 Verdicts say "decided by fallback rules", or corrections are missing

Usually a setting from a comparison run is still active in the terminal that started the server: `VERDICT_BACKEND=rules` forces the rules, and `REVIEW_ENABLED=0` turns off the review, so no corrections are written. Clear them and restart:

```powershell
Remove-Item Env:VERDICT_BACKEND, Env:REVIEW_ENABLED -ErrorAction SilentlyContinue
uvicorn backend.main:app --reload
```

Or start the server from a new terminal.

### 9.6 Verdicts always use `rules` even in a fresh terminal

The MLP model file is missing, or its features don't match the code (the terminal says `trained on a different feature set`). Retrain as in section 8.1.

### 9.7 Using a GPU

1. Run `nvidia-smi` to confirm an NVIDIA GPU, and note the CUDA Version in the top right.
2. `pip uninstall torch -y`
3. On pytorch.org, use the install selector: Windows, Pip, and a CUDA version no higher than the one above. Run the command it generates.
4. `python -c "import torch; print(torch.cuda.is_available())"` should print `True`. No code changes are needed; the models use the GPU automatically.

### 9.8 The web page shows `{"detail":"Not Found"}`

Check that `frontend/verity.html` exists and that `backend/main.py` has these lines after `app.include_router(...)`:

```python
from fastapi.staticfiles import StaticFiles
app.mount("/app", StaticFiles(directory="frontend", html=True), name="frontend")
```

### 9.9 Not enough space on drive C

Models download to `C:\Users\<your user name>\.cache\huggingface` by default. Run `setx HF_HOME "D:\hf_cache"` and reopen the terminal to use another drive.

### 9.10 Garbled characters or `UnicodeEncodeError`

Run `setx PYTHONUTF8 1` and reopen the terminal.

### 9.11 Seeing where the time goes

`backend/main.py` starts with `logging.basicConfig(level=logging.INFO, ...)`, so the terminal prints timings for every claim, for example `Claim 50 checked in 27.9s (retrieve 19.3s, verify 4.4s, review 4.3s)`. The web search usually takes most of it; that is the speed of the OpenAI API itself.

---

## 10. Team conventions

- **Work on a branch** and merge into main through a pull request once tests pass.
- **Don't commit** `.venv/`, `__pycache__/` or `ml/data/*.csv` (already in `.gitignore`).
- **Never put an API key in the code**; everything reads it from the environment.
- **Add a migration file whenever you change the schema**, see section 5.
- **Retrain and commit the new model whenever you change the features**, or everyone else falls back to the rules after pulling.

---

## 11. Known limitations

- The NLI, embedding and re-ranking models are English models; results on other languages are not guaranteed.
- Scanned PDFs have no text layer and need OCR first.
- In web mode, retrieval alone takes about 20 seconds per claim, limited by the OpenAI API.
- Recent models tend to refuse in `closed_book` mode; use `perturbed` mode for demos.
- The MLP was trained mostly on synthetic data. On real documents it can be unsure and send many claims to the LLM; training on generated real data (section 8.2) helps.
- The evaluation sets are small; treat small differences between configurations with caution.
- The database connection string lives in `practice/database.py`; read it from an environment variable before deploying anywhere public.