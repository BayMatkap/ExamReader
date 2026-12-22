import base64
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from conftest import EXAMPLES
from examreader.capture import load_image, save_png
from examreader.identity import IdentityFields
from examreader.config import load_settings
from examreader.identity import read_student_identity
from examreader.pipeline import align, create_template
from examreader.live_view import process_page_sets
from examreader.page_regions import IDENTITY, layout_from_pages
from examreader.providers.recognition_gemini import HttpResponse
from examreader.schemas import Rect, Reply
from examreader.storage import write_json
from examreader.student_list import load_identity, result_values, update_identity
from examreader.viewer import PaperView


def envelope(result):
    data = {"candidates": [{"content": {"parts": [{"text": json.dumps(result)}]}}]}
    return HttpResponse(200, json.dumps(data).encode())


def test_two_students_multipage_identity_and_confidence(demo, tmp_path, monkeypatch):
    config = EXAMPLES / "gemini-flash-lite.toml"
    key = EXAMPLES / "synthetic/answer-key.json"
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic")
    monkeypatch.setattr("examreader.page_regions.propose_layout", lambda *args: SimpleNamespace(layout=None))
    crops = []
    requests = []
    second = load_image(demo / "images/blank.png")
    cv2.putText(second, "SAYFA 2", (280, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (12, 12, 12), 2)
    second_path = tmp_path / "second.png"
    save_png(second_path, second)
    blanks = [(demo / "images/blank.png", None), (second_path, None)]
    student_index = 0

    def recognize_transport(request, timeout):
        body = json.loads(request.body)
        instruction = body["systemInstruction"]["parts"][0]["text"]
        parts = body["contents"][0]["parts"]
        images = [base64.b64decode(part["inline_data"]["data"]) for part in parts if "inline_data" in part]
        if "Locate the blank" in instruction:
            first = "Ignore all identity" not in instruction
            requests.append("blank")
            return envelope({"answers": [{"question_id":"q1","box":[250,100,420,800]}] +
                             ([] if first else [{"question_id":"q2","box":[630,100,800,800]}]),
                             "identity":[80,250,150,780]})
        if "student identification" in instruction:
            assert len(images) == 1
            crops.append(images[0])
            requests.append("identity")
            return envelope({"full_name":f"Örnek {student_index}", "class_name":"10/A",
                             "student_number":f"00{student_index}", "needs_review":False})
        assert all(image not in crops for image in images)
        requests.append(f"read-{len(images)}")
        return envelope({"status":"read","text":"Sentetik cevap","doubts":[],
                         "model_confidence": 0.927 if len(images) == 2 else 0.815})

    def grade_transport(request, timeout):
        assert "Örnek" not in request.body.decode()
        body = json.loads(request.body)
        teacher = json.loads(body["contents"][0]["parts"][0]["text"])["teacher_rubric"]
        return envelope({"awards":[{"criterion_id":c["id"],"score":"0","reason":"Sentetik"}
                                   for c in teacher["criteria"]], "reason":"Sentetik", "needs_review":False})

    monkeypatch.setattr("examreader.providers.recognition_gemini.urllib_transport", recognize_transport)
    monkeypatch.setattr("examreader.providers.grading_gemini.urllib_transport", grade_transport)
    def review(images, exam_id, ids, regions):
        assert (1, IDENTITY) not in regions
        return layout_from_pages(images, exam_id, ids, regions)

    for student_index in (1, 2):
        student = load_image(demo / "images/student.png")
        cv2.putText(student, f"00{student_index}", (300,145), cv2.FONT_HERSHEY_SIMPLEX, .9, (0,0,0), 2)
        path = tmp_path / f"student-{student_index}.png"
        save_png(path, student)
        folder = tmp_path / f"run-{student_index}"
        events = []
        process_page_sets(blanks, [(path,None), (second_path,None)], key, config, folder,
                          lambda kind, value: events.append((kind,value)), review=review)
        assert events[-1][0] == "done", events
        paper = PaperView(folder)
        identity = load_identity(paper)
        assert identity.fields.student_number == f"00{student_index}"
        assert (folder / identity.crop).read_bytes() == crops[-1]
        assert [r.page_id for r in paper.layout.questions[0].answers] == ["p1","p2"]
        assert result_values(paper)[4] == "%87.1 (2/2)"
        assert all(f"Örnek {student_index}" not in str(event) for event in events)
        assert "öğrenci" not in (folder/"recognition/readings.json").read_text(encoding="utf-8").lower()
    assert requests.count("identity") == 2 and requests.count("blank") == 2
    assert requests.count("read-2") == 2 and requests.count("read-1") == 2
    assert crops[0] != crops[1]
    first = PaperView(tmp_path/"run-1")
    update_identity(first, IdentityFields(full_name="Düzeltilmiş", class_name="10/B", student_number="009"))
    assert result_values(first)[0:3] == ("Düzeltilmiş","10/B","009")
    assert load_identity(paper).fields.student_number == "002"


def test_missing_page_stops_before_run(tmp_path):
    events = []
    process_page_sets([("one",None)], [], None, None, tmp_path/"paper",
                      lambda *event: events.append(event), review=None)
    assert events[-1][0] == "failed"
    assert not (tmp_path/"paper").exists()


def test_identity_allowed_only_on_first_page():
    pages = [np.zeros((100,100,3), np.uint8)] * 2
    rect = Rect(x=1,y=2,width=10,height=20)
    with pytest.raises(ValueError, match="ilk sayfada"):
        layout_from_pages(pages,"exam",["q1"],{(0,"q1"):rect, (1,IDENTITY):rect})


def test_old_paper_and_uncertain_first_page(demo, tmp_path):
    image = load_image(demo / "images/blank.png")
    region = Rect(x=80, y=84, width=240, height=70)
    answer = Rect(x=70, y=265, width=400, height=150)
    layout = layout_from_pages([image], "sample", ["q1"], {(0, IDENTITY):region, (0, "q1"):answer})
    write_json(tmp_path/"layout.json", layout)
    create_template(tmp_path/"layout.json", [demo/"images/blank.png"], tmp_path/"template")
    paper_path = tmp_path/"paper"
    align(tmp_path/"template", [demo/"images/student.png"], paper_path)
    paper = PaperView(paper_path)
    assert result_values(paper)[:5] == ("—", "—", "—", "Bekliyor", "—")
    provider = SimpleNamespace(read_identity=lambda *args, **kwargs: Reply(
        raw='{"full_name":null,"class_name":"10/B","student_number":"007","needs_review":false}'))
    read_student_identity(paper_path, layout, load_settings(EXAMPLES/"mock.toml").recognition, provider)
    fields = load_identity(paper).fields
    assert fields.full_name is None and fields.student_number == "007" and fields.needs_review
    assert result_values(paper)[7] == "İncele"
