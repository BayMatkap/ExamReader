import pytest
from pydantic import ValidationError

from examreader.evaluation import Reference, edit_distance, evaluate
from examreader.pipeline import run
from examreader.schemas import AnswerKey, Layout, Readings
from examreader.storage import read_model
from conftest import EXAMPLES


def test_edit_units_and_turkish_text():
    assert edit_distance("Işık", "ışık") == 1
    assert edit_distance("a b".split(), "a uzun b".split()) == 1
    assert edit_distance("", "ç") == 1


def test_reference_guards_and_empty_denominator(demo, settings, tmp_path):
    root = tmp_path/"paper"
    report = run(demo/"template", [demo/"images/student.png"], EXAMPLES / "synthetic/answer-key.json", settings, root)
    readings = read_model(root/"recognition/readings.json", Readings)
    ref = Reference(exam_id="fen-demo", questions={"q1": {"text":""}})
    metrics = evaluate(readings, report, ref)
    assert metrics["cer"] is None and metrics["character_edits"] > 0
    assert metrics["score_mae"] is None
    ref.questions["q1"].teacher_score = 10
    with pytest.raises(ValueError, match="maximum"):
        evaluate(readings, report, ref)
    ref.exam_id = "other"
    with pytest.raises(ValueError, match="Reference"):
        evaluate(readings, report, ref)


def test_invalid_layout_and_key():
    layout = read_model(EXAMPLES / "synthetic/layout.json", Layout).model_dump()
    layout["questions"][0]["answers"][0]["rect"]["width"] = 9999
    with pytest.raises(ValidationError):
        Layout.model_validate(layout)
    key = read_model(EXAMPLES / "synthetic/answer-key.json", AnswerKey).model_dump()
    key["questions"][0]["maximum"] = 3
    with pytest.raises(ValidationError):
        AnswerKey.model_validate(key)


def test_fully_graded_paper_total(demo, settings, tmp_path):
    # Independent, one-question exam variant reuses a known synthetic crop and rubric.
    from examreader.pipeline import create_template
    from examreader.storage import write_json

    layout = read_model(EXAMPLES / "synthetic/layout.json", Layout)
    key = read_model(EXAMPLES / "synthetic/answer-key.json", AnswerKey)
    layout.questions = layout.questions[:1]
    key.questions = key.questions[:1]
    write_json(tmp_path/"layout.json", layout)
    write_json(tmp_path/"key.json", key)
    create_template(tmp_path/"layout.json", [demo/"images/blank.png"], tmp_path/"template")
    report = run(tmp_path/"template", [demo/"images/student.png"], tmp_path/"key.json", settings,
                 tmp_path/"paper")
    assert report.pending == 0 and report.total == 2.5 and report.maximum == 4
