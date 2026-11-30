# Walkthrough: how this project works (Phases 0–2 and the MCP server)

Read this with the code open next to it. Each section is one file, in the order
data flows through the system. At the end there are questions an interviewer is
likely to ask, with answers.

---

## The big idea: why evaluation comes first

Most "chat with your PDF" projects stop at "I asked it a question and it
answered." That tells nobody whether it's any good.

RAG has two halves: **retrieval** (find the right text) and **generation** (the
LLM writes an answer from that text). If retrieval misses the right page, the
LLM can't answer correctly no matter how good it is. So we measure retrieval
first, on a fixed set of questions with known answers (the *golden set*), and
every later change has to move those numbers.

---

## 1. `models.py`: the data types

Three small classes: `Page`, `Chunk`, `SearchHit`. The important detail is that
every chunk carries `doc_id` and `page`. That's what makes citations ("see page
42") and evaluation possible.

## 2. `parse.py`: PDF to text

`parse_pdf()` returns a list of `Page`. Two options:
- **pdfplumber**: fast, simple, fine for normal text PDFs.
- **Docling**: understands layout and turns tables into markdown tables. Annual
  reports are full of tables, so this will matter. It's slower and heavier.

Both return the same type, so nothing downstream changes when you switch. That's
a design pattern worth naming in interviews: *same interface, swappable
implementation*.

Blank pages are skipped. If a PDF is scanned (images only), pdfplumber finds no
text and you'll get an error telling you to try Docling, which can do OCR.

## 3. `chunk.py`: splitting text

**Why chunk?** An embedding model turns a whole piece of text into one vector. A
page covering five topics becomes an average of all five and matches nothing
sharply. Smaller chunks give sharper vectors.

**How `_chunk_text` works:**
1. Split the page into paragraphs (blank-line separated).
2. If one paragraph is longer than `max_words`, cut it into overlapping pieces.
3. Pack paragraphs into chunks greedily until the next one wouldn't fit.
4. Start the next chunk with the last `overlap_words` of the previous one.

**Why overlap?** If the answer sentence sits right on a boundary, overlap makes
sure some chunk has it whole.

**Why never cross pages?** So each chunk has exactly one page number to cite.

Words stand in for tokens (roughly 0.75 words per token). Good enough here and
needs no tokenizer.

## 4. `embed.py`: text to vectors

Both embedders have the same methods: `fit`, `embed_documents`, `embed_query`.

- **TfidfEmbedder** scores words by how often they appear in a chunk versus how
  rare they are across all chunks. No neural network. It's the **baseline**: if
  the neural model can't beat it, something is wrong.
- **QwenEmbedder** uses Qwen3-Embedding-0.6B. Note `prompt_name="query"` in
  `embed_query`: this model was trained with an instruction prefix on queries
  only, and leaving it out hurts results. Documents get no prefix.

Every vector is **normalised** to length 1. Then cosine similarity is just a dot
product, which is what the store relies on.

## 5. `store.py`: finding nearest vectors

- **MemoryStore**: all vectors in one numpy matrix. Search = `matrix @ query`,
  then take the top k. `argpartition` finds the top k in O(n) without sorting
  everything. It's *exact* search.
- **PgVectorStore**: Postgres with the pgvector extension. `<=>` is cosine
  distance. It builds an **HNSW** index, which is *approximate*: much faster on
  big collections, but it can occasionally miss a true nearest neighbour.

That trade-off is exactly what the eval harness can measure: run the same golden
set against both stores, and if pgvector's recall is lower, tune the HNSW
settings (`ef_search`). We left defaults on purpose until there's evidence.

Start the database with `docker compose up -d`.

## 6. `pipeline.py`: putting it together

`ingest_folder()` = parse → chunk → fit embedder → embed → store → save to disk.

The index folder stores which embedder built it (`index.json`). Queries **must**
use the same embedder as the documents; mixing them silently returns garbage.
TF-IDF's vocabulary is part of the model, so it gets saved too (`tfidf.pkl`).

## 7. `evaluate.py`: the harness

Golden set format (JSONL, one per line):

```json
{"id": "q001", "question": "...", "answer": "...", "doc_id": "infosys-ar-2025", "pages": [42]}
```

`evaluate(search_fn, golden)` runs every question and computes:
- **recall@k**: fraction of questions where a correct page is in the top k.
- **MRR**: average of 1/rank of the first correct hit. Rank 1 → 1.0, rank 2 →
  0.5, not found → 0.

**Why label pages and not chunks?** Chunk IDs change whenever you change chunk
size. Page labels stay valid, so you can compare chunk sizes fairly.

`search_fn` is just a function, so any retriever (TF-IDF, Qwen, hybrid,
reranked) plugs in without changing the harness.

## 8. `cli.py`: commands

```
provenance ingest data/pdfs --out indexes/qwen --embedder qwen
provenance search indexes/qwen "your question"
provenance eval   indexes/qwen data/golden/golden.jsonl --show-misses
```

`--show-misses` is the most useful flag: read the misses and you'll usually see
why (a table that parsed badly, a question using different words than the doc).

## 9. Tests

`pytest` runs 41 tests. The end-to-end test generates a 3-page PDF, builds an
index and checks retrieval gets every question right. Run tests after every
change.

---

## 10. `mcp_server.py`: the MCP server

**What MCP is:** the Model Context Protocol is a standard for AI apps (Claude
Desktop, Cursor, VS Code and others) to call outside tools. You write a server
once, and any MCP client can use it. Think of it as USB for AI tools.

**What ours does:** it loads an index and exposes three tools:
- `search_documents(query, k)`: calls the same `index.search()` the eval uses,
  returns passages with doc_id, page and score. `k` is capped at 20 so a client
  can't pull the whole index into its context.
- `list_documents()`: so the model knows what it can search.
- `read_page(doc_id, page)`: a chunk is often too short, so the model can read
  the whole page around a hit. `_join_chunks` stitches the page's chunks back
  together and drops the words repeated by overlap.

**Design choices to talk about:**
- *No answer tool.* The client is already an LLM. Giving it evidence plus page
  numbers is cheaper and lets it combine our results with its own reasoning.
- *Typed outputs.* Each tool returns a Pydantic model, so the client gets a
  JSON schema and structured results, not a blob of text.
- *Errors the model can act on.* Bad input raises `ToolError` with a hint
  ("call list_documents to see what's indexed"). A plain exception would reach
  the model as a generic failure and it couldn't recover.
- *Transport: stdio.* The client launches `provenance-mcp` as a subprocess and
  talks over stdin/stdout. Nothing to host, nothing exposed on the network.

**Tests:** `tests/test_mcp_server.py` connects a real MCP client to the server
in-process and calls every tool, including the error cases.

Try it: build an index, add the config from the README to Claude Desktop,
restart it, and ask "what was revenue last year? cite the page".

## 11. `llm.py`: talking to an LLM

Groq, Gemini, Ollama, OpenRouter and many others all accept the same
"OpenAI-compatible" request: POST to `/chat/completions` with a model name and a
list of messages. So one small client covers all of them, and you switch
provider with an environment variable (`PROVENANCE_LLM=groq`).

Details worth knowing:
- **temperature 0**, so the same question gives (nearly) the same answer and
  eval runs are comparable.
- **Retries on 429 and 5xx** with backoff. Free tiers rate-limit hard, and an
  eval run makes dozens of calls.
- **`requests`, not a vendor SDK.** One dependency, and you can see exactly what
  is sent. `tests/test_llm.py` runs a tiny fake server on localhost to check the
  request format and the retry logic, so the tests need no API key.

## 12. `answer.py`: answers with citations

1. Retrieve the top-k passages.
2. Put them in the prompt numbered `[1]`, `[2]`, ... each with doc and page.
3. The system prompt says: answer only from these, cite every fact as `[n]`,
   copy numbers exactly, and if the answer isn't there, reply with one fixed
   refusal sentence.
4. `parse_answer` pulls the `[n]` markers out with a regex and maps each to its
   (doc, page).

**Catching invented citations.** If the model writes `[7]` but only got 5
passages, that citation is dropped and recorded in `invalid_citations`. That's
a cheap, exact hallucination check, and it's measured in the eval.

**Why a fixed refusal string?** So refusals can be detected reliably and
counted, instead of guessing whether "the documents don't say" was a refusal.

**`<think>` tags.** Reasoning models like Qwen3 write their thinking inside
`<think>...</think>`. That gets stripped before parsing, so a `[9]` the model
considered while thinking doesn't count as a citation.

## 13. `answer_eval.py`: scoring the answers

Retrieval metrics say whether the right page reached the LLM. These say what
the LLM did with it. For every golden question it generates an answer and
records:

| Metric | Meaning |
|---|---|
| `correct` | the expected answer is in the reply (all numbers must match; for text, most words) |
| `citation_hit` | at least one cited page is a correct page |
| `citation_precision` | share of cited pages that are correct |
| `invalid_cites` | share of answers citing a source that wasn't given |
| `false_refusal` | refused although the answer was in the docs |
| `correct_refusal` | refused on a question marked `"answerable": false` |
| `faithful` | (with `--judge`) an LLM says every claim is supported by the cited text |

**Why both string match and an LLM judge?** String match is free and
predictable but misses paraphrases ("Rs 1.6 lakh crore" vs "Rs 1,62,990
crore"). A judge understands meaning but can be wrong too. Reporting both and
reading where they disagree (`--show-wrong`) is the honest approach.

**Unanswerable questions.** Add a few questions the documents can't answer,
with `"answerable": false`. A good system refuses them. Without these, a model
that makes up confident answers would look just as good as one that doesn't.

**Diagnosing a wrong answer:** check retrieval first. If the right page wasn't
in the top k (`provenance eval --show-misses`), fix retrieval. If it was there
and the answer is still wrong, it's a prompt or model problem.

---

## Your job for Phase 0: the golden set

1. Download 5–10 public PDFs (e.g. Infosys and TCS annual reports) into `data/pdfs/`.
   Give them short file names like `infosys-ar-2025.pdf`; the name becomes `doc_id`.
2. Copy `data/golden/golden.example.jsonl` to `golden.jsonl`.
3. Write ~50 questions. For each, find the page(s) in your PDF viewer.
4. Mix types: exact numbers, table lookups, "why" questions, questions that use
   different words from the document.

This is the one part only a human can do well, and it's what makes your results
believable.

---

## Interview questions you should be able to answer

**Why did you build evaluation before the chatbot?**
Retrieval quality caps answer quality. Without numbers I can't tell if a change
helped. With a golden set every decision (chunk size, model, index) is measured.

**How did you pick chunk size?**
Started at 200 words / 40 overlap, then ran the eval at a few sizes and picked
the best recall@5. (Do this experiment and put the table in the README.)

**Why page-level labels?**
They survive re-chunking, so experiments are comparable.

**Cosine vs dot product?**
Same thing once vectors are normalised, and dot product is cheaper.

**Exact vs approximate search?**
Numpy is exact; HNSW in pgvector is approximate and much faster at scale. I'd
measure recall on both before tuning HNSW.

**Why a TF-IDF baseline?**
To prove the neural model earns its cost. Keyword search is also strong on exact
terms like product names and numbers, which is why hybrid search is Phase 4.

**What would you do next?**
Hybrid BM25 + vector search, a cross-encoder reranker, and routing table
questions to DuckDB. Each one gets justified by the eval numbers.

**What is MCP and why did you add it?**
A standard protocol for AI apps to call tools. Wrapping retrieval as an MCP
server means any assistant (Claude, Cursor) can search my documents and cite
pages, without me building a separate integration for each.

**Why doesn't the MCP server generate answers?**
The client is already an LLM. The server's job is good evidence with
provenance; the client writes the answer. Keeps it fast and key-free.

**How do you stop the model making things up?**
Three layers: it only sees numbered passages and must cite them; citations are
checked against what it was given and invented ones are counted; and the golden
set includes unanswerable questions, so I measure whether it refuses instead of
guessing.

**How do you evaluate the answers, not just retrieval?**
Correctness against expected answers, citation hit rate and precision,
false-refusal rate, correct-refusal rate on unanswerable questions, and an
optional LLM-as-judge faithfulness score. I compare string match against the
judge and read where they disagree.

**Why temperature 0?**
Repeatable eval runs. If the score changes, I want it to be because I changed
something, not because of sampling noise.

**Which LLM did you use and why?**
Any OpenAI-compatible provider plugs in. I tested with free tiers (Groq,
Gemini) and a local model through Ollama, and compared them with the same
eval. (Fill in your real numbers once you run it.)
