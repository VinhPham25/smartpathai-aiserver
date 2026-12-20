# SmartPathAI AI server

FastAPI service that turns academic PDFs into a Neo4j knowledge graph, then supports graph RAG chat, semantic search, and quiz generation.

The website lives in the sibling repo [`Smart-Path-AI`](https://github.com/gt-big-data/Smart-Path-AI). Express calls this service via `PYTHON_SERVICE_URL`. Interactive API docs: [http://localhost:8000/docs](http://localhost:8000/docs) once the server is up.

Two-repo laptop setup (clone, `.env`, Docker): [Smart-Path-AI/ONBOARDING.md](https://github.com/gt-big-data/Smart-Path-AI/blob/main/ONBOARDING.md) (same steps as workspace `docs/ONBOARDING.md`).

## What it does

1. Accept a PDF (`POST /process-pdf`).
2. Extract **text + tables** with pdfplumber (header/footer cropped).
3. If the first page looks **handwritten / scanned**, switch the whole file to **Google Document AI OCR**.
4. Otherwise also extract **embedded images** with PyMuPDF (`fitz`), skipping tiny/decorative ones.
5. Classify subject (`math` / `science` / `english` / `history` / `default`) unless the caller passed `subject`.
6. **Pass 1:** chunk text → GPT-6 Luna → JSON nodes/relationships.
7. **Pass 2:** each image → GPT-6 Luna vision + page text → more JSON nodes/relationships.
8. Bulk upsert into Neo4j (APOC merge), enforce one center `Topic`, generate **embeddings**.

Tables are extracted today but **not** sent into graph generation. That is a known gap, not a hidden feature.

## Layout

```text
smartpathai-aiserver/
├── api.py                 # FastAPI app + /process-pdf orchestration
├── pdfparser.py           # pdfplumber, Document AI OCR, PyMuPDF images
├── helpers.py             # OpenAI, JSON/Cypher, RAG chat, quizzes, embeddings
├── Neo4jHandler.py        # Driver + APOC bulk upsert
├── generate_cypher_prompts/
│   ├── basePrompt.txt
│   ├── mathPrompt.txt, sciencePrompt.txt, englishPrompt.txt, historyPrompt.txt
│   └── imagePrompt.txt    # Vision pass
├── tests/                 # Image extraction + vision helpers
├── benchmarks/
├── keys/                  # GCP service-account JSON (gitignored)
├── uploads/               # Temp PDFs during processing (gitignored)
├── DOCUMENT_AI_SETUP.md
├── DEBUG.md               # Python 3.13 / pandas install
└── docker.md
```

`image_extraction_ideas.md` and `image_extraction_implementation.md` are **design notes**. The two-pass image pipeline is already in `pdfparser.py`, `helpers.py` (`chat_generate_json_for_image`), and `api.py`. Prefer the code over those files.

## Prerequisites

- Python **3.11** (Docker image). 3.8 in older docs is stale. 3.13 often cannot build pinned `pandas`/`pillow` — see [DEBUG.md](DEBUG.md).
- Neo4j (Aura or local) with the **APOC** plugin
- OpenAI API key
- Optional: Google Document AI processor + service account (handwritten PDFs)

## Install and run

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # or: uv pip install -r requirements.txt
cp .env.example .env               # then fill in real values
uvicorn api:app --reload --port 8000
```

Docker (image listens on **8080**):

```bash
docker build -t smartpathai-aiserver .
docker run --rm -p 8000:8080 --env-file .env smartpathai-aiserver
```

Open [http://localhost:8000/docs](http://localhost:8000/docs).

## Environment

See [`.env.example`](.env.example).

| Variable | Required | Purpose |
|----------|----------|---------|
| `OPENAI_API_KEY` | Yes | Graph gen, vision, chat, quizzes, embeddings |
| `QUIZ_CLARIFY_SERVICE_TOKEN` | Yes for quiz clarifications | Shared secret required from the Node proxy |
| `OPENAI_API_BASE_URL` | No | Override OpenAI base URL |
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | No | Use a non-OpenAI provider (OpenRouter, Mistral, …) for chat/grading. Fall back to the `OPENAI_*` values. See [`.env.example`](.env.example) |
| `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL` | No | Embeddings provider. Defaults to OpenAI `text-embedding-3-small`; changing it requires re-running `/generate-embeddings` |
| `NEO4J_URI` | Yes | Aura: `neo4j+ssc://….databases.neo4j.io` if `neo4j+s://` fails SSL |
| `NEO4J_USERNAME` | Yes | Often the Aura instance id, not `neo4j` |
| `NEO4J_PASSWORD` | Yes | |
| `GCP_PROJECT_ID` | OCR only | Document AI |
| `GCP_LOCATION` | OCR only | Usually `us` |
| `DOCAI_PROCESSOR_ID` | OCR only | Processor id |
| `GOOGLE_APPLICATION_CREDENTIALS` | OCR only | Path to `keys/<service-account>.json` |

`LOG_LEVEL` and `BATCH_SIZE` in older examples are **not** read by the code.

Never commit `.env` or `keys/`.

## PDF pipeline (detail)

### Text / tables (`pdfparser.py`)

- Crop top/bottom 10% of each page (headers/footers).
- Parallel page parse via a thread pool.
- Tables become pandas DataFrames (logged / available, unused by `/process-pdf`).

### Handwritten OCR

`_page_is_handwritten()` rasterizes page 0 and checks pixel standard deviation (`> 75`). If it trips:

- Entire PDF goes to Document AI (`_extract_with_document_ai`).
- Returns text only: `tables=[]`, `images=[]` (no vision pass on this path).
- Missing GCP env vars raise `ValueError`.

Setup: [DOCUMENT_AI_SETUP.md](DOCUMENT_AI_SETUP.md).

### Embedded images (PyMuPDF)

`PDFParser.extract_images()`:

- Dedupes by xref
- Skips images smaller than **100×100**
- Keeps `png` / `jpeg` / `webp` / `gif`
- Skips images larger than **10 MB**

Pass 2 sends each image as base64 to GPT-6 Luna with nearby page text (`imagePrompt.txt`). Results merge into the same node/rel lists before one Neo4j upsert.

Deprecated: `chat_generate_cypher_for_image` (raw Cypher). Production uses **JSON**: `chat_generate_json` and `chat_generate_json_for_image`.

### After upsert

- Merge duplicate named nodes
- One center `:Topic {isCenter: true}`; connect orphans
- `store_node_embeddings` with `text-embedding-3-small` (failure is logged, not fatal)

Cancellation: `POST /cancel-processing` increments a generation counter. The process loop **does not** check it yet (incompatible with current batching).

## Models

| Job | Model |
|-----|--------|
| Text JSON, subject classify, RAG chat, quizzes, Node-side grading | `gpt-6-luna` |
| Image JSON | `gpt-6-luna` |
| Node embeddings | `text-embedding-3-small` |

## HTTP API

`GET /` redirects to `/docs`. CORS allows `localhost:5173`, `localhost:4000`, and the Vercel frontend.

| Method | Path | What |
|--------|------|------|
| `POST` | `/process-pdf` | Multipart `file`; query `graph_id?`, `subject?`. Returns `graph_id`, chunk/image counts |
| `POST` | `/cancel-processing` | Bump cancel generation (not wired through the processor yet) |
| `POST` | `/generate-conversation-response` | Graph RAG chat (`user_input`, `graph_id`) |
| `POST` | `/chat` | Alias of the conversation endpoint |
| `GET` | `/view-graph` | Nodes + relationships for `graph_id` |
| `GET` | `/graph-subject` | Subject from `:GraphMetadata` |
| `GET` | `/search-graph` | Keyword node search |
| `GET` | `/semantic-search-graph` | Embedding cosine search (`top_k` default 10) |
| `POST` | `/generate-embeddings` | Re-embed an existing graph |
| `GET` | `/generate-questions` | Legacy question gen |
| `POST` | `/questions/{graph_id}` | LangChain quiz; `length` ∈ {5,10,15}; `format` / `question_type` |
| `GET` | `/list-graphs` | Distinct `graphId`s |
| `DELETE` | `/delete-graph` | `DETACH DELETE` that graph |
| `POST` | `/verify-answer` | LLM verify + Neo4j confidence (the **website** grades in Node instead) |

### Example: process a PDF

```bash
curl --request POST \
  --url 'http://localhost:8000/process-pdf' \
  --header 'Content-Type: multipart/form-data' \
  --form file=@notes.pdf
```

### Example: view a graph

```bash
curl 'http://localhost:8000/view-graph?graph_id=YOUR_GRAPH_ID'
```

## Called from Express

`Smart-Path-AI/server` uses `PYTHON_SERVICE_URL` (default is the Cloud Run AI URL). Proxied:

- `/process-pdf`, `/cancel-processing`
- `/view-graph`, `/search-graph`, `/semantic-search-graph`
- `/generate-conversation-response`
- `/questions/{graph_id}`

Not proxied (Python-only unless you call them yourself): `/list-graphs`, `/delete-graph`, `/generate-embeddings`, `/graph-subject`, `/debug-key`.

Node `/chat/*` is Mongo chat history, **not** this `/chat` alias.

## Practice-exam diagrams

Sample-exam pages are supplied to vision extraction as full-page images. Questions
can retain one structured `diagram`: a linear-axis line/scatter `plot`, or a
`node_link` network, tree or flowchart. Generation creates new diagram givens
together with the question and key; numerical tasks use the existing Python
sandbox. Express validates and stores the diagram with the exam, and React draws
it as SVG. Existing text-only saved exams remain compatible with schema version 2.

Unreadable essential givens and unsupported visual types still produce an
unavailable question, excluded from scoring. Self-loops and opposite-direction
arrows are supported, including Markov-chain diagrams. Per-question extraction,
mapping and generation errors exclude the affected question instead of aborting
the exam. Specialized circuit symbols, molecular structures, anatomy, multiple
figures per question, and logarithmic axes are not supported by these schemas.

Deterministic checks: `python -m pytest tests/test_practice_exam_diagrams.py`.
These mock model calls and do not measure live vision accuracy.

## Tests

```bash
# from this repo, with .venv active
python -m pytest tests/test_extract_images.py
```

`tests/test_chat_generate_cypher_for_image.py` covers the deprecated Cypher helper.

## Docker

See [docker.md](docker.md). `requirements-render.txt` is a slimmer Render set and **omits** PyMuPDF / Document AI — image and OCR paths may be missing on that deploy.

## Troubleshooting

- OpenAI key invalid or out of credit
- Neo4j paused, wrong URI (`neo4j+s://` vs `neo4j+ssc://`), or APOC missing (`bulk_upsert_graph` fails)
- Encrypted PDF / no extractable text (try Document AI path)
- Handwritten PDF without GCP credentials
- Port confusion: container **8080**, host **8000** (`-p 8000:8080`)
