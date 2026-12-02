"""Provenance web app: FastAPI on top of `provenance.service`.

Run locally:   uvicorn app:app --reload        (then open http://localhost:8000)
On Vercel:     detected automatically; answers go through Vercel AI Gateway,
               signed in with the deployment's OIDC token (no API key stored).
"""

from __future__ import annotations

import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # src layout: make `provenance` importable without installing

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402

from provenance import service  # noqa: E402
from provenance.llm import get_llm  # noqa: E402

app = FastAPI(
    title="Provenance",
    description="Answers from your documents, traced to the page.",
    version="0.3.0",
)

INDEX_HTML = (ROOT / "web" / "index.html").read_text(encoding="utf-8")

# Best-effort per-IP limit. Each serverless instance keeps its own counts, so
# this stops casual abuse of the AI budget rather than being a hard guarantee.
RATE_LIMIT, RATE_WINDOW = 12, 60.0
_hits: dict[str, deque] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def _rate_limited(ip: str) -> bool:
    now = time.monotonic()
    q = _hits[ip]
    while q and now - q[0] > RATE_WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return True
    q.append(now)
    return False


def _llm_for(request: Request):
    provider = os.environ.get("PROVENANCE_LLM")
    if os.environ.get("VERCEL") and provider in (None, "", "vercel"):
        # Default on Vercel: AI Gateway, signed in with the per-request OIDC token.
        return get_llm("vercel", api_key=request.headers.get("x-vercel-oidc-token"))
    return get_llm(provider or None)  # e.g. PROVENANCE_LLM=groq + GROQ_API_KEY


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return INDEX_HTML


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.get("/api/sample")
def sample() -> dict:
    return service.sample_info()


@app.get("/api/ask")
def ask_sample(request: Request, question: str, k: int = 5):
    """Ask the built-in sample library. Handy for links and quick checks."""
    return _answer(request, {"question": question, "k": k})


@app.post("/api/ask")
async def ask(request: Request):
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "body must be valid JSON"}, status_code=400)
    # The LLM call blocks on network I/O; run it off the event loop.
    return await run_in_threadpool(_answer, request, payload)


def _answer(request: Request, payload):
    if _rate_limited(_client_ip(request)):
        return JSONResponse({"error": "Too many questions. Please wait a minute."}, status_code=429)
    try:
        llm = _llm_for(request)
    except RuntimeError as e:  # missing LLM credentials
        return JSONResponse({"error": f"LLM not configured: {e}"}, status_code=503)
    try:
        return service.ask(payload, llm)
    except service.BadRequest as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:  # LLM provider errors, rate limits, timeouts
        print(f"answer failed: {type(e).__name__}: {e}")  # shows in Vercel runtime logs
        return JSONResponse({"error": f"The language model call failed ({type(e).__name__})."}, status_code=502)
