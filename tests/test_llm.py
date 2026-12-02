"""Exercise the real HTTP client against a local fake OpenAI-compatible server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from provenance.llm import OpenAICompatibleLLM, get_llm


@pytest.fixture
def fake_server():
    state = {"requests": [], "fail_first": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
            if not self.path.startswith("/v1/"):
                data = b'{"error": "no such route"}'
                self.send_response(404)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if state["fail_first"] > 0:
                state["fail_first"] -= 1
                self.send_response(429)
                self.send_header("retry-after", "0")
                self.end_headers()
                return
            reply = {"choices": [{"message": {"content": "pong: " + body["messages"][1]["content"]}}]}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", state
    httpd.shutdown()


def test_sends_openai_format_and_reads_reply(fake_server):
    url, state = fake_server
    llm = OpenAICompatibleLLM(url, "test-model", api_key="secret")
    assert llm.chat("be brief", "ping") == "pong: ping"
    req = state["requests"][0]
    assert req["path"] == "/v1/chat/completions"
    assert req["auth"] == "Bearer secret"
    assert req["body"]["model"] == "test-model" and req["body"]["temperature"] == 0.0
    assert req["body"]["messages"][0] == {"role": "system", "content": "be brief"}


def test_retries_after_rate_limit(fake_server):
    url, state = fake_server
    state["fail_first"] = 2
    assert OpenAICompatibleLLM(url, "m").chat("s", "hi") == "pong: hi"
    assert len(state["requests"]) == 3


def test_presets_need_their_api_key(monkeypatch):
    monkeypatch.delenv("PROVENANCE_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        get_llm("groq")
    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm = get_llm("groq", model="other-model")
    assert llm.model == "other-model" and "groq.com" in llm.base_url
    assert get_llm("ollama").api_key is None
    with pytest.raises(ValueError):
        get_llm("nope")


def test_vercel_preset_takes_gateway_key_oidc_or_explicit_token(monkeypatch):
    for v in ("PROVENANCE_LLM_BASE_URL", "AI_GATEWAY_API_KEY", "VERCEL_OIDC_TOKEN"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(RuntimeError, match="AI_GATEWAY_API_KEY or VERCEL_OIDC_TOKEN"):
        get_llm("vercel")
    assert get_llm("vercel", api_key="per-request").api_key == "per-request"
    monkeypatch.setenv("VERCEL_OIDC_TOKEN", "oidc")
    llm = get_llm("vercel")
    assert llm.api_key == "oidc" and llm.base_url == "https://ai-gateway.vercel.sh/v1"
    assert llm.model == "google/gemini-2.5-flash-lite"


def test_client_errors_carry_the_providers_message(fake_server):
    from provenance.llm import LLMError

    url, state = fake_server
    with pytest.raises(LLMError, match="404 from"):
        OpenAICompatibleLLM(url.replace("/v1", "/nope"), "m").chat("s", "hi")
