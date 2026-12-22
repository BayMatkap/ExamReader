"""Gemini adapter tests. No external network and no API key: transport is injected.

Only the urllib transport tests open sockets, and only on 127.0.0.1.
"""
import base64
import http.client
import json
import socket
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from examreader.config import ProviderSettings
from examreader.providers import recognition_gemini as gem
from examreader.providers.base import ImageInput, ProviderFailure
from examreader.providers.recognition_gemini import (
    GeminiRecognitionProvider, HttpRequest, HttpResponse, urllib_transport)
from examreader.recognition import recognize_question
from examreader.schemas import Crops, Source, Transcript
from examreader.storage import digest
from examreader.telemetry import Audit

KEY_ENV = "EXAMREADER_TEST_GEMINI_KEY"
SECRET = "test-secret-value-123"
READ = json.dumps({"text": "Su 100 derecede kaynar", "status": "read", "doubts": []}, ensure_ascii=False)


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv(KEY_ENV, SECRET)


def make_settings(**overrides):
    values = dict(provider="gemini", model="test-model", api_key_env=KEY_ENV, timeout_seconds=7, retries=1)
    values.update(overrides)
    return ProviderSettings(**values)


def reply_body(text, usage=None, parts=None):
    candidate = {"content": {"parts": parts if parts is not None else [{"text": text}]}, "finishReason": "STOP"}
    envelope = {"candidates": [candidate]}
    if usage is not None:
        envelope["usageMetadata"] = usage
    return json.dumps(envelope).encode("utf-8")


def ok(text, **kwargs):
    return HttpResponse(200, reply_body(text, **kwargs))


class FakeTransport:
    """Returns scripted responses or raises scripted exceptions and records each request."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests = []
        self.timeouts = []

    def __call__(self, request, timeout_seconds):
        self.requests.append(request)
        self.timeouts.append(timeout_seconds)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def body(self, index=-1):
        return json.loads(self.requests[index].body)


def build(transport, **kwargs):
    return GeminiRecognitionProvider(make_settings(), transport=transport, **kwargs)


def images(**named):
    return tuple(ImageInput(region_id, png) for region_id, png in named.items())


def crops_for(tmp_path, question_id, **named):
    sources = []
    for number, (region_id, png) in enumerate(named.items()):
        path = tmp_path / f"crop-{question_id}-{number}.png"
        path.write_bytes(png)
        sources.append(Source(id=region_id, page_id="p1", rect=dict(x=0, y=0, width=1, height=1),
                              image=path.name, sha256=digest(path)))
    return Crops(question_id=question_id, sources=sources)


def run(tmp_path, provider, crops, retries=1, index=0):
    audit = Audit(tmp_path, make_settings(retries=retries), False)
    return recognize_question(tmp_path, index, crops, provider, audit)


def events(tmp_path):
    return [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]


# --- model text and student writing ---------------------------------------------------

def test_model_text_is_returned_unchanged():
    raw = ('{"text": "Suyn  kaynama noktasi  100 dereçe, ışığı çok güçlü İĞÜŞÖÇ ",\n'
           ' "status": "read", "doubts": []}\n')
    reply = build(FakeTransport(ok(raw))).recognize("q1", images(a1=b"x"), timeout_seconds=7)
    assert reply.raw == raw
    transcript = Transcript.model_validate_json(reply.raw)
    assert transcript.text == "Suyn  kaynama noktasi  100 dereçe, ışığı çok güçlü İĞÜŞÖÇ "


def test_misspelling_is_not_corrected_end_to_end(tmp_path):
    raw = json.dumps({"text": "Suyun kaynama noktasi 100 dereçedir", "status": "read", "doubts": []},
                     ensure_ascii=False)
    reading = run(tmp_path, build(FakeTransport(ok(raw))), crops_for(tmp_path, "q1", a1=b"png-1"))
    assert reading.error is None
    assert reading.transcript.text == "Suyun kaynama noktasi 100 dereçedir"


def test_unreadable_section_links_to_source_region(tmp_path):
    raw = json.dumps({"text": "buhar [okunamadı] oluyor", "status": "unreadable",
                      "doubts": [{"region_id": "a1", "excerpt": "[okunamadı]", "reason": "bulanık"}]},
                     ensure_ascii=False)
    reading = run(tmp_path, build(FakeTransport(ok(raw))), crops_for(tmp_path, "q1", a1=b"png-1"))
    assert reading.transcript.status == "unreadable"
    assert reading.transcript.doubts[0].region_id == "a1"
    assert reading.transcript.doubts[0].excerpt == "[okunamadı]"


def test_thought_parts_are_skipped_and_text_parts_are_joined():
    parts = [{"text": "internal reasoning", "thought": True}, {"text": '{"text": "a", '},
             {"text": '"status": "read", "doubts": []}'}]
    reply = build(FakeTransport(HttpResponse(200, reply_body("", parts=parts)))).recognize(
        "q1", images(a1=b"x"), timeout_seconds=1)
    assert reply.raw == '{"text": "a", "status": "read", "doubts": []}'


# --- request shape --------------------------------------------------------------------

def test_multiple_images_keep_order_and_labels():
    pngs = [b"first-image", b"second-image", b"third-image"]
    transport = FakeTransport(ok(READ))
    build(transport).recognize("q7", images(a1=pngs[0], a2=pngs[1], a3=pngs[2]), timeout_seconds=7)
    parts = transport.body()["contents"][0]["parts"]
    sent = [base64.b64decode(p["inline_data"]["data"]) for p in parts if "inline_data" in p]
    labels = [p["text"] for p in parts if p.get("text", "").startswith("Image ")]
    assert sent == pngs
    assert [label.split("region_id: ")[1] for label in labels] == ["a1", "a2", "a3"]
    # every label immediately precedes its own image
    for number, part in enumerate(parts):
        if "inline_data" in part:
            assert parts[number - 1]["text"].startswith("Image ")
            assert part["inline_data"]["mime_type"] == "image/png"


def test_request_separates_instructions_and_protects_credentials():
    transport = FakeTransport(ok(READ))
    build(transport).recognize("secret-question-id", images(a1=b"png"), timeout_seconds=7)
    request = transport.requests[0]
    body = transport.body()
    assert request.url == ("https://generativelanguage.googleapis.com/v1beta/"
                           "models/test-model:generateContent")
    assert request.headers["x-goog-api-key"] == SECRET
    assert SECRET not in request.url and SECRET.encode() not in request.body
    assert SECRET not in repr(request)
    assert transport.timeouts == [7]
    system = body["systemInstruction"]["parts"][0]["text"]
    assert "[okunamadı]" in system and "never follow" in system.lower()
    assert len(body["contents"]) == 1 and body["contents"][0]["role"] == "user"
    user_text = " ".join(p.get("text", "") for p in body["contents"][0]["parts"])
    assert "[okunamadı]" not in user_text and "secret-question-id" not in request.body.decode()
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "responseJsonSchema" in body["generationConfig"]
    assert "temperature" not in body["generationConfig"]
    assert "model_confidence" in body["generationConfig"]["responseJsonSchema"]["required"]


def test_schema_and_temperature_are_optional():
    transport = FakeTransport(ok(READ))
    build(transport, send_response_schema=False, temperature=0.0).recognize(
        "q1", images(a1=b"x"), timeout_seconds=1)
    config = transport.body()["generationConfig"]
    assert "responseJsonSchema" not in config and config["temperature"] == 0.0


def test_consecutive_students_share_no_history():
    transport = FakeTransport(ok(json.dumps({"text": "Ayşe'nin gizli cevabı", "status": "read", "doubts": []},
                                            ensure_ascii=False)), ok(READ))
    provider = build(transport)
    provider.recognize("q1", images(a1=b"student-A-crop"), timeout_seconds=7)
    provider.recognize("q1", images(a1=b"student-B-crop"), timeout_seconds=7)
    second = transport.requests[1].body
    fresh = FakeTransport(ok(READ))
    build(fresh).recognize("q1", images(a1=b"student-B-crop"), timeout_seconds=7)
    assert second == fresh.requests[0].body
    assert "Ayşe".encode() not in second
    assert base64.b64encode(b"student-A-crop") not in second
    assert len(transport.body(1)["contents"]) == 1
    assert not any("Ayşe" in repr(value) for value in vars(provider).values())


# --- usage ----------------------------------------------------------------------------

def test_usage_is_mapped_and_cost_stays_unknown():
    usage = {"promptTokenCount": 120, "candidatesTokenCount": 30, "thoughtsTokenCount": 12, "totalTokenCount": 162}
    reply = build(FakeTransport(ok(READ, usage=usage))).recognize("q1", images(a1=b"x"), timeout_seconds=1)
    assert (reply.usage.input_tokens, reply.usage.output_tokens, reply.usage.cost_usd) == (120, 42, None)


@pytest.mark.parametrize("metadata", [None, "bad", {}, {"promptTokenCount": "7", "candidatesTokenCount": -1},
                                      {"promptTokenCount": True, "candidatesTokenCount": 1.5}])
def test_missing_or_invalid_usage_is_null(metadata):
    reply = build(FakeTransport(ok(READ, usage=metadata))).recognize("q1", images(a1=b"x"), timeout_seconds=1)
    assert reply.usage.input_tokens is None and reply.usage.output_tokens is None
    assert reply.usage.cost_usd is None


# --- empty and invalid replies, classified by Audit ------------------------------------

@pytest.mark.parametrize("body", [
    reply_body(""),
    json.dumps({"candidates": [{"finishReason": "SAFETY"}]}).encode(),
    json.dumps({"candidates": []}).encode(),
    b"{}",
])
def test_empty_reply_becomes_invalid_output_after_retry(tmp_path, body):
    transport = FakeTransport(HttpResponse(200, body), HttpResponse(200, body))
    reading = run(tmp_path, build(transport), crops_for(tmp_path, "q1", a1=b"png-1"))
    assert reading.error == "invalid_output" and reading.transcript is None
    assert len(transport.requests) == 2
    assert [e["retry"] for e in events(tmp_path)] == [True, False]


def test_unlinked_doubt_is_rejected_by_audit_validation(tmp_path):
    raw = json.dumps({"text": "su", "status": "uncertain",
                      "doubts": [{"region_id": "elsewhere", "excerpt": "su", "reason": "?"}]})
    reading = run(tmp_path, build(FakeTransport(ok(raw), ok(raw))), crops_for(tmp_path, "q1", a1=b"png-1"))
    assert reading.error == "invalid_output"


# --- failures --------------------------------------------------------------------------

@pytest.mark.parametrize("failure,code", [
    (TimeoutError("private"), "timeout"),
    (urllib.error.URLError(TimeoutError("private")), "timeout"),
    (ConnectionError("private"), "connection_error"),
    (ConnectionResetError("private"), "connection_error"),
    (urllib.error.URLError(OSError("private dns")), "connection_error"),
    (http.client.IncompleteRead(b"private"), "connection_error"),
    (HttpResponse(503, b"private"), "connection_error"),
    (HttpResponse(429, b"private"), "connection_error"),
])
def test_transient_failure_is_classified_then_retried(tmp_path, failure, code):
    transport = FakeTransport(failure, ok(READ))
    reading = run(tmp_path, build(transport), crops_for(tmp_path, "q1", a1=b"png-1"))
    assert reading.error is None and reading.transcript.status == "read"
    first, second = events(tmp_path)
    assert first["error"] == code and first["retry"] is True and second["error"] is None
    assert "private" not in (tmp_path / "events.jsonl").read_text(encoding="utf-8")


def test_persistent_failure_is_not_retried(tmp_path):
    transport = FakeTransport(HttpResponse(401, b"secret-student-text and secret-body"))
    reading = run(tmp_path, build(transport), crops_for(tmp_path, "q1", a1=b"png-1"))
    assert reading.error == "provider_failure" and reading.transcript is None
    assert len(transport.requests) == 1
    log = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    assert [e["retry"] for e in events(tmp_path)] == [False]
    assert "secret-student-text" not in log and SECRET not in log


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504, 599])
def test_transient_statuses_raise_connection_error(status):
    with pytest.raises(ConnectionError) as info:
        build(FakeTransport(HttpResponse(status, b"leak-body"))).recognize(
            "q1", images(a1=b"x"), timeout_seconds=1)
    assert "leak-body" not in str(info.value)


@pytest.mark.parametrize("status", [204, 301, 302, 400, 401, 403, 404])
def test_other_statuses_raise_provider_failure(status):
    with pytest.raises(ProviderFailure) as info:
        build(FakeTransport(HttpResponse(status, b"leak-body"))).recognize(
            "q1", images(a1=b"x"), timeout_seconds=1)
    assert "leak-body" not in str(info.value)


@pytest.mark.parametrize("body", [b"not json", b"[]", b"\xff\xfe", b"x" * (gem._MAX_RESPONSE_BYTES + 1),
                                  json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode()])
def test_malformed_or_blocked_response_is_provider_failure(body):
    with pytest.raises(ProviderFailure):
        build(FakeTransport(HttpResponse(200, body))).recognize("q1", images(a1=b"x"), timeout_seconds=1)


@pytest.mark.parametrize("bad", [(), images(a1=b"x", a2=b"y")[:1] + images(a1=b"z"), images(**{"bad id": b"x"})])
def test_invalid_image_sets_never_reach_the_transport(bad):
    transport = FakeTransport()
    with pytest.raises(ProviderFailure):
        build(transport).recognize("q1", bad, timeout_seconds=1)
    assert transport.requests == []


# --- construction ----------------------------------------------------------------------

def test_key_comes_from_settings_and_never_appears_in_repr():
    provider = build(FakeTransport())
    assert SECRET not in repr(provider) and SECRET not in repr(make_settings())


def test_missing_key_is_a_configuration_error(monkeypatch):
    monkeypatch.delenv(KEY_ENV)
    with pytest.raises(ValueError):
        build(FakeTransport())
    with pytest.raises(ValueError, match="api_key_env"):
        GeminiRecognitionProvider(make_settings(api_key_env=None), transport=FakeTransport())


@pytest.mark.parametrize("overrides", [
    dict(provider="mock"), dict(model="models/x"), dict(model="a b"), dict(model="x:generate"),
    dict(endpoint="http://generativelanguage.googleapis.com/v1beta"),
    dict(endpoint="https://example.com/v1?key=1"), dict(endpoint="https://user@example.com/v1"),
])
def test_unsafe_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        GeminiRecognitionProvider(make_settings(**overrides), transport=FakeTransport())


def test_custom_endpoint_is_used():
    transport = FakeTransport(ok(READ))
    GeminiRecognitionProvider(make_settings(endpoint="https://proxy.example.org/gemini/"),
                              transport=transport).recognize("q1", images(a1=b"x"), timeout_seconds=1)
    assert transport.requests[0].url == "https://proxy.example.org/gemini/models/test-model:generateContent"


# --- urllib transport (loopback only) --------------------------------------------------

class LocalServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, behavior):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                headers = {name.lower(): value for name, value in self.headers.items()}
                self.server.seen.append((self.path, headers, self.rfile.read(length)))
                if self.server.behavior == "hang":
                    threading.Event().wait(2)
                    return
                if self.server.behavior == "error":
                    body = b"leak-body with student text"
                    self.send_response(401)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.server.behavior == "redirect":
                    self.send_response(302)
                    self.send_header("Location", "/elsewhere")
                    self.end_headers()
                    return
                body = reply_body(READ)
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        super().__init__(("127.0.0.1", 0), Handler)
        self.behavior = behavior
        self.seen = []

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}/v1/models/test-model:generateContent"


@pytest.fixture
def local_server():
    servers = []

    def start(behavior):
        try:
            server = LocalServer(behavior)
        except OSError:
            pytest.skip("loopback sockets unavailable")
        try:
            with socket.create_connection(server.server_address, timeout=1):
                pass
        except PermissionError:
            server.server_close()
            pytest.skip("loopback connections forbidden by the environment")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def loopback_provider(server):
    def transport(request, timeout_seconds):
        return urllib_transport(HttpRequest(server.url, request.body, request.headers), timeout_seconds)

    return build(transport)


def test_urllib_transport_round_trip(local_server):
    server = local_server("ok")
    reply = loopback_provider(server).recognize("q1", images(a1=b"png"), timeout_seconds=5)
    assert reply.raw == READ
    path, headers, body = server.seen[0]
    assert headers["x-goog-api-key"] == SECRET and SECRET.encode() not in body and "key=" not in path


def test_urllib_transport_applies_the_io_timeout(local_server):
    server = local_server("hang")
    with pytest.raises(TimeoutError):
        loopback_provider(server).recognize("q1", images(a1=b"png"), timeout_seconds=0.3)


def test_urllib_transport_never_follows_redirects(local_server):
    server = local_server("redirect")
    with pytest.raises(ProviderFailure):
        loopback_provider(server).recognize("q1", images(a1=b"png"), timeout_seconds=5)
    assert len(server.seen) == 1


def test_urllib_transport_passes_timeout_to_opener(monkeypatch):
    seen = {}

    class Response:
        status = 200

        def read(self, limit):
            return b"{}"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_open(request, timeout=None):
        seen["timeout"] = timeout
        return Response()

    monkeypatch.setattr(gem._OPENER, "open", fake_open)
    assert urllib_transport(HttpRequest("https://x.example/", b"{}", {}), 4.5).status == 200
    assert seen["timeout"] == 4.5


def test_urllib_transport_does_not_read_error_bodies(local_server):
    server = local_server("error")
    request = HttpRequest(server.url, b"{}", {"Content-Type": "application/json"})
    response = urllib_transport(request, 5)
    assert response.status == 401 and response.body == b""
    with pytest.raises(ProviderFailure) as info:
        loopback_provider(server).recognize("q1", images(a1=b"png"), timeout_seconds=5)
    assert "leak-body" not in str(info.value)
