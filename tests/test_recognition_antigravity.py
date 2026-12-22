import base64
import io
import json
from pathlib import Path

import pytest

from examreader.config import load_settings
from examreader.providers import build_grader, build_image_reader, build_recognizer
from examreader.providers import recognition_antigravity as acp
from examreader.providers.base import ImageInput, ProviderFailure
from examreader.providers.grading_openai import OpenAICompatibleGradingProvider
from examreader.schemas import Reply, Transcript


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "antigravity-cli.toml"


def test_config_routes_images_to_antigravity_and_grades_to_deploy(monkeypatch):
    monkeypatch.setenv("DEPLOY_API_KEY", "test-only")
    settings = load_settings(EXAMPLE)
    assert isinstance(build_recognizer(settings.recognition), acp.AntigravityRecognitionProvider)
    assert isinstance(build_image_reader(settings.recognition), acp.AntigravityRecognitionProvider)
    assert settings.recognition.api_key_env is None
    assert settings.recognition.thought_level == "low"
    assert isinstance(build_grader(settings.grading), OpenAICompatibleGradingProvider)
    assert settings.grading.model == load_settings(EXAMPLE.with_name("deploy-deepseek.toml")).grading.model


def test_transcription_and_optional_reads_send_images_and_labels(monkeypatch):
    requests = []

    def fake(model, blocks, timeout, thought_level):
        requests.append(blocks)
        return Reply(raw="{}")

    monkeypatch.setattr(acp, "_run", fake)
    reader = build_recognizer(load_settings(EXAMPLE).recognition)
    reader.recognize("private-question-id", (ImageInput("a1", b"one"), ImageInput("a2", b"two")),
                     prompt_images=(ImageInput("q", b"context"),), timeout_seconds=5)
    reader.locate_page(b"blank", ["q1"], first_page=False, timeout_seconds=5)
    reader.read_identity(b"identity", timeout_seconds=5)

    assert [base64.b64decode(block["data"]) for block in requests[0] if block["type"] == "image"] == [
        b"context", b"one", b"two"
    ]
    assert requests[0][3]["text"] == "region_id: a1"
    assert "private-question-id" not in str(requests[0])
    assert "omit identity" in requests[1][0]["text"]
    assert "leading zeros" in requests[2][0]["text"]


def response(request_id, result):
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def stream(*events):
    return io.BytesIO(b"\n".join(json.dumps(event).encode("utf-8") for event in events))


def startup():
    return [response(1, {"protocolVersion": 1, "agentCapabilities": {"promptCapabilities": {"image": True}}}),
            response(2, {"sessionId": "fresh-session"}), response(3, {})]


def update(kind, **fields):
    return {"method": "session/update", "params": {"sessionId": "fresh-session",
                                                    "update": {"sessionUpdate": kind, **fields}}}


def test_acp_opens_one_session_and_collects_only_final_answer_text(tmp_path):
    stdin = io.BytesIO()
    source = {"type": "image", "mimeType": "image/png", "data": "cG5n"}
    answer = '{"status":"read","text":"Türkce","doubts":[],"model_confidence":0.91}'
    stdout = stream(
        *startup(), update("agent_thought_chunk", content={"type": "text", "text": "ignored"}),
        update("agent_message_chunk", content={"type": "text", "text": answer[:19]}),
        update("agent_message_chunk", content={"type": "text", "text": answer[19:]}),
        response(4, {"stopReason": "end_turn"}),
    )
    reply = acp._read_image_turn(stdin, stdout, tmp_path, "chosen-model", [source])
    assert reply.raw == answer
    assert Transcript.model_validate_json(reply.raw).text == "Türkce"
    requests = [json.loads(line) for line in stdin.getvalue().splitlines()]
    assert [request["method"] for request in requests] == [
        "initialize", "session/new", "session/set_config_option", "session/prompt"
    ]
    assert requests[1]["params"]["mcpServers"] == []
    assert requests[2]["params"]["value"] == "chosen-model"
    assert requests[3]["params"]["prompt"] == [source]


def test_low_is_selected_before_sending_images(tmp_path):
    stdin = io.BytesIO()
    confirmed = {"configOptions": [{"id": "thought_level", "currentValue": "low"}]}
    acp._read_image_turn(stdin, stream(*startup(), response(4, confirmed),
                                       response(5, {"stopReason": "end_turn"})),
                         tmp_path, "chosen-model", [], thought_level="low")
    requests = [json.loads(line) for line in stdin.getvalue().splitlines()]
    assert requests[3]["params"]["configId"] == "thought_level"
    assert requests[3]["params"]["value"] == "low"
    with pytest.raises(ProviderFailure, match="thinking level"):
        acp._read_image_turn(io.BytesIO(), stream(*startup(), response(4, {})),
                             tmp_path, "chosen-model", [], thought_level="low")


@pytest.mark.parametrize(("event", "error"), [
    (update("tool_call"), ProviderFailure),
    ({"method": "session/request_permission", "id": 10}, ProviderFailure),
    ({"id": 4, "error": {"message": "RESOURCE_EXHAUSTED: private"}}, ConnectionError),
    ({"id": 4, "error": {"message": "Authentication required: private"}}, ProviderFailure),
    (response(4, {"stopReason": "max_tokens"}), ValueError),
])
def test_rejects_tool_requests_and_maps_incomplete_turns(tmp_path, event, error):
    with pytest.raises(error) as caught:
        acp._read_image_turn(io.BytesIO(), stream(*startup(), event), tmp_path, "model", [])
    assert "private" not in str(caught.value)
