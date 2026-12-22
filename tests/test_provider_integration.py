import json
from pathlib import Path

import pytest

from examreader.cli import main
from examreader.providers import grading_gemini, recognition_gemini

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("recognizer,grader", [("gemini","mock"), ("mock","gemini"), ("gemini","gemini")])
def test_cli_stage_selection(demo, tmp_path, monkeypatch, recognizer, grader):
    fixture_path = demo / "images/fixture.json"
    items = json.loads(fixture_path.read_bytes())["items"]
    calls = []
    transcripts = iter(item["transcript"] for item in items)

    def transport_for(module, stage):
        def send(request, timeout):
            calls.append(stage)
            if stage == "recognition":
                parts = json.loads(request.body)["contents"][0]["parts"]
                assert parts[1]["text"] == "Printed question context (reference only)"
                assert parts[2]["inline_data"]["mime_type"] == "image/png"
                assert parts[3]["text"].startswith("Image 1 of")
            raw = next(transcripts) if stage == "recognition" else items[0]["proposal"]
            body = {"candidates":[{"content":{"parts":[{"text":json.dumps(raw)}]}}]}
            return module.HttpResponse(200, json.dumps(body).encode())
        return send

    monkeypatch.setenv("EXAM_TEST_KEY", "test-only")
    for module, stage in [(recognition_gemini, "recognition"), (grading_gemini, "grading")]:
        monkeypatch.setattr(module, "urllib_transport", transport_for(module, stage))
    config = tmp_path/"settings.toml"
    sections = []
    for stage, provider in [("recognition",recognizer), ("grading",grader)]:
        model = "fixture-v1" if provider == "mock" else f"test-{stage}"
        sections.append(f'[{stage}]\nprovider="{provider}"\nmodel="{model}"\n'
                        f'fixture="{fixture_path.as_posix()}"\napi_key_env="EXAM_TEST_KEY"\n')
    config.write_text("\n".join(sections), encoding="utf-8")
    root = tmp_path/"paper"
    assert main(["run","--template",str(demo/"template"),"--pages",str(demo/"images/student.png"),
                 "--config",str(config),"--key",str(EXAMPLES / "synthetic/answer-key.json"),"--out",str(root)]) == 0
    result = json.loads((root/"grading/result.json").read_bytes())
    assert result["questions"][0]["score"] == "2.5" and result["pending"] == 1
    assert calls.count("recognition") == (2 if recognizer == "gemini" else 0)
    assert calls.count("grading") == (1 if grader == "gemini" else 0)
