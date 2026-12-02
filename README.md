# Provenance

**Live demo: [provenance-rag.vercel.app](https://provenance-rag.vercel.app)** · ask about this project's own docs, or upload a PDF.

Ask questions about PDFs and get answers with page citations. The twist is that I built the evaluation first: every change to parsing, chunking or retrieval gets measured against a golden set of questions, so I can say how good retrieval is, not just that it works.

**Status:** retrieval, eval harness, cited answers, an MCP server and a deployed web app are done. Hybrid search and a reranker are next.

## How it works

```
PDFs ──parse──▶ pages ──chunk──▶ chunks ──embed──▶ vectors ──▶ store (numpy / pgvector)
                                                                   │
question ──embed──────────────────────────────────────────▶ top-k search
                                                                   │
golden set (question → correct pages) ─────────▶ recall@k, MRR ◀──┤
                                                                   ▼
                                     LLM answers from numbered passages, cites [1] [2]
                                                                   │
golden set (expected answers) ──▶ correctness, citation accuracy, refusals, faithfulness
```

- **Parsing:** pdfplumber by default, Docling optional (handles tables and layout much better)
- **Chunking:** paragraph-aware, ~200 words with 40 words of overlap, never crosses a page, so each chunk has one page to cite
- **Embeddings:** Qwen3-Embedding-0.6B, plus a TF-IDF baseline to compare against
- **Storage:** in-memory numpy for experiments, Postgres + pgvector (HNSW) for the real thing
- **Eval:** recall@1/3/5/10 and MRR, labelled at page level so labels survive chunking changes
- **Answers:** any OpenAI-compatible LLM (Groq, Gemini, or Ollama locally, all free). Citations are checked against the passages the model actually saw, and invented ones are dropped and counted
- **Answer eval:** correctness, citation hit rate and precision, invalid citations, false refusals, correct refusals on unanswerable questions, and an optional LLM-as-judge faithfulness score

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core + tests
pip install -e ".[embed]"          # Qwen embeddings (downloads ~1.2 GB the first time)

# put PDFs in data/pdfs/, then write data/golden/golden.jsonl (see golden.example.jsonl)
provenance ingest data/pdfs --out indexes/tfidf --embedder tfidf
provenance ingest data/pdfs --out indexes/qwen  --embedder qwen

provenance search indexes/qwen "What was total revenue in FY25?"
provenance eval indexes/tfidf data/golden/golden.jsonl
provenance eval indexes/qwen  data/golden/golden.jsonl --show-misses

pytest
```

## Web app

```bash
pip install -e ".[dev]"
export PROVENANCE_LLM=groq GROQ_API_KEY=...    # or gemini / ollama, see below
uvicorn app:app --reload                       # http://localhost:8000
```

- **Two sources:** the built-in sample library (this README and the walkthrough, split by section) or your own PDF.
- **PDFs are read in the browser** with pdf.js; only page text is sent, so big files don't hit the 4.5 MB serverless upload limit and nothing is stored.
- **BM25 retrieval** on the server: no model download, indexes a few hundred pages in milliseconds. Indexes are cached by content hash, so follow-up questions skip re-indexing.
- **Clickable citations** open the exact passage the model was given.
- **API:** `POST /api/ask` with `{"question", "pages"?, "k"?}`, `GET /api/ask?question=` for the sample library, `GET /api/sample`, interactive docs at `/docs`.
- **Deployed on Vercel** (FastAPI, auto-deploys on every push to `main`). Answers go through Vercel AI Gateway, which signs in with the deployment's own OIDC token, so no API key is stored. A per-IP rate limit protects the AI budget.

## Ask questions

Pick a free LLM provider:

```bash
export PROVENANCE_LLM=groq   GROQ_API_KEY=...       # free key at console.groq.com
# or
export PROVENANCE_LLM=gemini GEMINI_API_KEY=...     # free key at aistudio.google.com
# or run fully local, no key
ollama pull qwen3:4b && export PROVENANCE_LLM=ollama
```

```bash
provenance ask indexes/qwen "What was total revenue in FY25?" --show-sources
provenance eval-answers indexes/qwen data/golden/golden.jsonl --judge --show-wrong --save results/answers.json
```

Example output shape:

```
Total revenue was Rs 1,62,990 crore [1], up 6.1% [2].

[1] infosys-ar-2025, page 12
[2] infosys-ar-2025, page 13
```

## Use it from Claude or Cursor (MCP)

Provenance also runs as an MCP server, so an AI assistant can search your documents directly and cite the pages it used.

```bash
pip install -e ".[mcp]"
provenance-mcp indexes/qwen        # or set PROVENANCE_INDEX
```

Tools it exposes:

| Tool | What it does |
|---|---|
| `search_documents(query, k)` | top-k passages with doc, page and score |
| `list_documents()` | what's indexed, with page and chunk counts |
| `read_page(doc_id, page)` | full text of one page, for reading around a hit |

Claude Desktop config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "provenance": {
      "command": "provenance-mcp",
      "env": { "PROVENANCE_INDEX": "/absolute/path/to/indexes/qwen" }
    }
  }
}
```

There's deliberately no "answer" tool. The client is already an LLM, so the server hands it the evidence with page numbers and lets it write the answer. No API key needed on the server side.

## Results

Retrieval:

| Setup | recall@1 | recall@5 | MRR@10 |
|---|---|---|---|
| TF-IDF baseline | – | – | – |
| Qwen3-Embedding-0.6B | – | – | – |

Answers (k=5):

| LLM | correct | citation_hit | invalid_cites | false_refusal | faithful |
|---|---|---|---|---|---|
| – | – | – | – | – | – |

(Filled in as I run experiments on the real golden set.)

## Roadmap

- [x] Phase 0: golden set format and metrics
- [x] Phase 1: parse, chunk, embed, store, retrieve, evaluate
- [x] Phase 2: answers with page citations, scored for correctness and faithfulness
- [x] Phase 3: FastAPI + web UI, deployed on Vercel
- [ ] Phase 4: hybrid search (BM25 + vectors), reranker, table questions via DuckDB
- [x] MCP server: expose search over your documents to Claude, Cursor and other MCP clients
