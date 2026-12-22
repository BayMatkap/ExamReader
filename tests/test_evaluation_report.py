from pathlib import Path
from uuid import uuid4

import pytest

from examreader.evaluation import Reference
from examreader.evaluation_report import summarize
from examreader.pipeline import run
from examreader.schemas import Readings
from examreader.storage import read_model

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_paired_papers_and_coverage(demo, settings, tmp_path):
    root = tmp_path/"paper"
    grades = run(demo/"template", [demo/"images/student.png"], EXAMPLES / "synthetic/answer-key.json", settings, root)
    reads = read_model(root/"recognition/readings.json", Readings)
    ref = Reference(exam_id=grades.exam_id,run_id=grades.run_id,
                    questions={"q1":{"text":"", "teacher_score":"1.5"}, "q2":{"teacher_score":2}})
    first = reads, grades, ref
    other = uuid4()
    second = tuple(doc.model_copy(deep=True, update={"run_id":other}) for doc in first)
    second[0].questions[0].transcript = None
    second[0].questions[0].error = "timeout"
    second[2].questions["q1"].teacher_score = None
    report = summarize([first, second])
    assert report["papers"] == 2
    first_q, second_q = report["questions"]
    assert first_q["character_edits"] == 14 and first_q["cer"] is None
    assert first_q["word_edits"] == 3 and first_q["wer"] is None
    assert first_q["missing_text_pairs"] == 1 and first_q["score_mae"] == 1
    assert first_q["mean_signed_error"] == 1 and first_q["missing_score_pairs"] == 1
    assert second_q["pending"] == 2 and second_q["score_mae"] is None
    assert report["overall"]["review_rate"] == 0.5
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([first, first])
    with pytest.raises(ValueError, match="run_id"):
        summarize([(reads,grades,second[2])])
