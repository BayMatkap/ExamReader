from types import SimpleNamespace

import cv2

from examreader.capture import load_image, save_png
from examreader.live_view import process_paper, process_photos
from examreader.schemas import Layout
from examreader.storage import read_model
from examreader.viewer import PaperView
from conftest import EXAMPLES


def test_live_paper_publishes_real_stages(demo, tmp_path):
    config = demo / "live-test.toml"
    config.write_text((EXAMPLES / "mock.toml").read_text().replace("generated/", "images/"))
    events = []
    output = tmp_path / "paper"
    process_paper(demo / "template", [demo / "images/student.png"], EXAMPLES / "synthetic/answer-key.json",
                  config, output, lambda kind, value: events.append((kind, value)))
    assert events[-1][0] == "done", events
    assert sum(kind == "published" for kind, _ in events) == 4
    assert any("İstek 1" in value for kind, value in events if kind == "log")
    paper = PaperView(output)
    pictures, notes = paper.question(0, "grading")
    assert len(pictures) >= 5
    assert all((output / filename).is_file() for filename in pictures.values())
    assert "PUANLAMA" in notes


def test_live_paper_rejects_missing_pages(demo, tmp_path):
    events = []
    output = tmp_path / "paper"
    process_paper(demo / "template", [], EXAMPLES / "synthetic/answer-key.json", EXAMPLES / "mock.toml",
                  output, lambda kind, value: events.append((kind, value)))
    assert events[-1][0] == "failed"
    assert not output.exists()


def test_manual_review_continues_after_layout_detection_fails(demo, tmp_path, monkeypatch):
    monkeypatch.setattr("examreader.live_view.propose_layout", lambda *args: SimpleNamespace(layout=None))
    config = tmp_path / "mock.toml"
    config.write_text((EXAMPLES / "mock.toml").read_text().replace(
        "generated/fixture.json", (demo / "images/fixture.json").as_posix()))
    expected = read_model(EXAMPLES / "synthetic/layout.json", Layout)
    output = tmp_path / "paper"
    events = []

    def review(blank, exam_id, question_ids, layout, proposal):
        assert exam_id == expected.exam_id
        assert question_ids == [q.id for q in expected.questions]
        assert layout is None and proposal is None
        assert not output.exists()
        return blank, expected

    process_photos(demo / "images/blank.png", demo / "images/student.png", EXAMPLES / "synthetic/answer-key.json",
                   config, output, lambda kind, value: events.append((kind, value)), review=review)
    assert events[-1][0] == "done", events
    assert PaperView(output).reports["grading"].provider == "mock"


def test_sideways_photos_can_use_an_upright_template(demo, tmp_path):
    template = tmp_path / "reference" / "template"
    template.mkdir(parents=True)
    for name in ("blank-0.png", "layout.json"):
        (template / name).write_bytes((demo / "template" / name).read_bytes())
    blank, student = tmp_path / "sideways-blank.png", tmp_path / "sideways-student.png"
    for target, name in ((blank, "blank.png"), (student, "student.png")):
        save_png(target, cv2.rotate(load_image(demo / "images" / name), cv2.ROTATE_90_CLOCKWISE))
    config = tmp_path / "mock.toml"
    config.write_text((EXAMPLES / "mock.toml").read_text().replace(
        "generated/fixture.json", (demo / "images/fixture.json").as_posix()))
    events = []
    output = tmp_path / "paper"
    process_photos(blank, student, EXAMPLES / "synthetic/answer-key.json", config, output,
                   lambda kind, value: events.append((kind, value)), rotation=cv2.ROTATE_90_COUNTERCLOCKWISE)
    assert events[-1][0] == "done", events
    paper = PaperView(output)
    assert all(q.sources and q.error is None for q in paper.segments.questions)
