# Session 3 — RAG Foundations

A teaching repo for the *Agentic AI Mastery* cohort. It builds a Retrieval-Augmented Generation pipeline over an engineered MakeMyTrip customer-support corpus, then walks the audience through **five queries that break naive RAG in five different ways**, and rebuilds the pipeline one technique at a time to fix them.

The point isn't to land at a "best" pipeline. It's to learn the **toolkit**: chunking, query transformation, hybrid retrieval, re-ranking — each aimed at a specific failure mode, each with a cost. RAG is a toolkit, not a ladder. One query (Q3 — a booking ID) never gets fixed; that's the deliberate bridge to Session 4 on agents.

## Prerequisites

- **Python 3.11 or newer** — `uv` will manage the actual interpreter for you, but the host system needs `python` on `PATH`.
- **uv** — the package manager. Install one of these ways:
  - macOS: `brew install uv`
  - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
  - Windows: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`
- **A Gemini API key** — get one at <https://aistudio.google.com/apikey>. Paid Tier-1 is recommended; the free tier's embedding rate limit can stall the indexer.
- *(optional, voice demo only)* **portaudio** — needed by `sounddevice`. On macOS: `brew install portaudio`. On Debian/Ubuntu: `sudo apt install libportaudio2`.
- *(optional, notebooks)* nothing extra to install — `uv sync --extra notebooks` brings Jupyter and ipywidgets in for you.

The MakeMyTrip support corpus is **already in `data/`** — you don't need to download or unzip anything. The repo is self-contained.

## Quick start

```bash
# 1 · install. `uv sync` reads pyproject.toml, creates a local .venv/, and
#     installs every base dependency listed there (langchain, chromadb,
#     chainlit, pypdf, sentence-transformers, …). Versions are pinned by
#     uv.lock so everyone gets the same set.
#
#     `--all-extras` additionally installs three optional groups (notebooks,
#     voice, dev). See "Optional extras — what they enable" right below to
#     decide if you need them; drop --all-extras for a slim install of just
#     the Chainlit console.
uv sync --all-extras

# 2 · set your API key
cp .env.template .env
#   → open .env and replace `your-aistudio-api-key-here` with your real key

# 3 · sanity-check that the environment is wired up
uv run python -c "from rag import config; config.validate(); print('ok')"

# 4 · build the vector + BM25 indices (one-time, hits the Gemini embedding API)
uv run python -m indexer.build_indices
#   → takes ~3–5 min; persists to ./indices/

# 5 · launch the Chainlit console (the live demo surface)
uv run chainlit run console/app.py
#   → opens http://localhost:8000 with the five canned-query buttons
#     and a B0–B5 pipeline switcher in the settings (⚙) panel
```

## Optional extras — what they enable

The base `uv sync` (without `--all-extras`) is enough to launch the **Chainlit console** end to end. The three optional groups in `pyproject.toml`'s `[project.optional-dependencies]` add capabilities you only need for specific things:

| Extra | Add it if you want to … | What it pulls in |
|---|---|---|
| `notebooks` | open and run the **6 teaching notebooks** under `notebooks/` in Jupyter Lab — the recommended way to explore the repo | `jupyter`, `ipywidgets`, `matplotlib` |
| `voice` | try the optional **Gemini Live voice demo** (`uv run python -m voice.voice_rag`) — speak a question, hear a grounded answer | `google-genai`, `sounddevice` — and **portaudio** on the host (`brew install portaudio` on macOS) |
| `dev` | **run the test suite** (`pytest tests/`) or lint the codebase | `pytest`, `ruff` |

You can pull an extra into your `.venv` two ways:

- **Upfront** — `uv sync --extra notebooks` (or `--all-extras` for everything, like the Quick Start does).
- **On the fly** — `uv run --extra notebooks <command>` — uv installs the extra into the same `.venv` if it isn't there yet, then runs the command. The Jupyter command in the [Notebooks](#notebooks--the-recommended-way-to-explore) section uses this form, so you don't need to install Jupyter ahead of time.

> **First-run note.** Pipelines B4/B5 use a cross-encoder re-ranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`, ~80 MB). On its first call the model downloads from HuggingFace and is cached locally; subsequent runs are fast and offline.

> **Single-process Chroma.** The vector store is a local on-disk Chroma collection. Two processes touching it at once corrupt the HNSW segments. **Close the Chainlit console** before running notebooks 03–06, before re-running the indexer, or before any diagnostic that opens `indices/`.

## The five queries

Ordered by where they get fixed — Q1 first, Q4 last, Q3 never, Q5 already works on naive RAG.

| # | Query | Failure mode | Fixed at |
|---|---|---|---|
| Q1 | *Cancellation fee for a Pilgrimage international ticket, 30 hours before?* | naive chunking shreds the §4.3 fee table | **B1** structure-aware chunking |
| Q2 | *Is the convenience fee refundable for international flights?* | §7.2 is dry legalese; casual query ranks support chats above it | **B2** query transformation (HyDE) |
| Q3 | *Is booking IXG-284756 eligible for a refund right now?* | a booking ID can't be embedded; even BM25 can't out-rank common words | **never** — needs an agent (Session 4) |
| Q4 | *Family of four on IndiGo Saver: two no-shows + two cancelled 3h before. Total refund?* | multi-clause; the deciding §6.1 lies deep in the candidate pool | **B4** cross-encoder re-ranking |
| Q5 | *Air India cancelled my flight. Will I get my money back?* | — | **B0** already (the honest contrast) |

## The six pipelines

| Key | Composition | Block |
|---|---|---|
| `B0_naive` | naive chunks + dense retrieval | baseline failure |
| `B1_structured` | + structure-aware chunking (tables extracted whole) | fixes **Q1** |
| `B2_query_transform` | + HyDE query transformation (additive) | fixes **Q2** |
| `B3_hybrid_metadata` | + hybrid (dense ⊕ BM25) + metadata-filtered + conflict-aware generation | the Q3 wall |
| `B4_reranked` | + cross-encoder re-ranking over a wide hybrid pool | fixes **Q4** |
| `B5_full` | everything + query decomposition for multi-hop robustness | culmination |

Each pipeline is wired in `rag/pipelines.py`. The console's pipeline switcher is literally `list(PIPELINES.keys())`.

## Notebooks — the recommended way to explore

Most readers should start here. The notebooks walk the same arc as the live session, end to end, and you can step through them at your own pace.

### Start Jupyter

```bash
uv run --extra notebooks jupyter lab notebooks/
#   or:  uv run --extra notebooks jupyter notebook notebooks/
```

`uv run --extra notebooks …` resolves and installs the `notebooks` extra (Jupyter, ipywidgets, matplotlib) on the fly before launching — so it works whether or not you ran `uv sync --extra notebooks` (or `--all-extras`) earlier. If those deps are already installed, the `--extra` flag is a harmless no-op.

Either command opens Jupyter in your browser with the six notebooks listed. Pick `01_first_rag.ipynb` to begin.

**Prefer an IDE?** Open any `.ipynb` directly in **VS Code** or **Zed** — both have native Jupyter support. Make sure the kernel is set to the project's `.venv` (in VS Code: *Select Kernel → Python Environments → .venv*).

### Recommended order, and what each notebook needs

| # | Notebook | Needs the prebuilt `indices/`? |
|---|---|---|
| 01 | `01_first_rag.ipynb` — end-to-end RAG on a 2-page PDF (the smallest possible build) | **no** — builds its own tiny in-memory store |
| 02 | `02_the_five_loaders.ipynb` — every loader turning a source type into `Document`s | **no** — only reads files |
| 03 | `03_building_the_index.ipynb` — load → chunk → embed → store, end to end | **no** — builds its own `indices_demo/` and uses that |
| 04 | `04_fixing_q1_structure_aware_chunking.ipynb` — the orphaned §4.3 row; B1 → INR 4,400 | **yes** |
| 05 | `05_fixing_q2_query_transformation.ipynb` — §7.2 #5 → #2 via HyDE; B2 answers reliably | **yes** |
| 06 | `06_reranking_and_the_wall.ipynb` — §6.1 #11 → #3 via re-ranking · Q5 contrast · Q3 → agents | **yes** |

So the absolute minimum to run **everything** is:

```bash
# Read pyproject.toml → resolve deps → make a local .venv/ → install
# everything under [project] dependencies (langchain, chromadb, chainlit,
# pypdf, sentence-transformers, …). Optional extras are not pulled in here;
# the `uv run --extra notebooks ...` below adds Jupyter on the fly.
uv sync

# Copy the env template, then open .env and paste in your Gemini API key.
cp .env.template .env

# Load all 5 source types → chunk → embed each chunk via the Gemini API →
# persist a Chroma collection + a BM25 pickle under `indices/`. One-time,
# ~3–5 min. Notebooks 04–06 read from here.
uv run python -m indexer.build_indices

# Resolve the `notebooks` optional extra (jupyter, ipywidgets, matplotlib)
# into the same .venv, then start Jupyter Lab on the notebooks/ folder.
uv run --extra notebooks jupyter lab notebooks/
```

> **Note.** `indices/` and `indices_demo/` are `.gitignore`d on purpose — they're large and reproducible. Every fork rebuilds its own via `python -m indexer.build_indices` (or, for the demo store, by running notebook 03).

### Two rules while you work in the notebooks

1. **Don't open the Chainlit console at the same time as notebooks 03–06.** They all open the same on-disk Chroma store; concurrent access corrupts it. (Notebook 03 is safe alongside the console because it writes to a *different* directory, `indices_demo/`.)
2. **Restart the kernel between notebooks** if anything starts behaving oddly — a leftover Chroma client handle is the usual culprit.

## Repo layout

```
rag/                core library — config, loaders, chunkers, embeddings,
                    stores, retrievers, transformers, generation, pipelines
indexer/            one-shot indexer that hits the Gemini embedding API
console/            Chainlit two-pane console (chat + retrieval trace)
voice/              optional Gemini Live voice front-end
notebooks/          01–06, the teaching arc
data/               the MakeMyTrip support corpus
tests/              failure-locked tests on the canned queries
indices/            generated; not committed — rebuild with the indexer
indices_demo/       generated by notebook 03; throwaway
```

## Backend toggle

`RAG_BACKEND` in `.env` switches the chat + embedding backend.

- `ai_studio` *(default)* — Generative Language API. Needs `GOOGLE_API_KEY`. Tier-1 paid recommended; free-tier embedding limits are tight on the master-index build.
- `vertex` — Vertex AI. Needs `GCP_PROJECT` (and optionally `GCP_LOCATION`, `GOOGLE_APPLICATION_CREDENTIALS`).

Both paths are exercised by the same code; `rag/config.py` validates them at every entry point.

## Voice (optional)

```bash
uv run python -m voice.voice_rag
```

Exposes `pipelines.run("B5_full", ...)` as a tool on a Gemini Live model — speak a question, get a grounded answer aloud. Try Q4 (works); try Q3 (does not — the agents bridge).

## Tests

```bash
uv run pytest tests/
```

`tests/test_naive_fails.py` and `tests/test_rebuild_works.py` lock the failure / success behaviour of the canned queries. These predate the most recent query renumbering and may need adjusting — see `console/canned_queries.py` for the current definitions.

## A short reading list

- `rag/pipelines.py` — every pipeline composition in one file.
- `rag/retrievers.py` — dense, sparse, hybrid, RRF, metadata-filtered, cross-encoder re-rank.
- `console/canned_queries.py` — the five engineered queries with their failure modes.
