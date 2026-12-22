import json

import cv2
import numpy as np
import pytest

from examreader import pipeline
from examreader.capture import load_image, save_png
from examreader.cli import main
from examreader.preprocessing import align_page
from examreader.schemas import Rect
from examreader.segmentation import crop_region
from conftest import EXAMPLES


def get(path):
    return json.loads(path.read_bytes())


def test_cli_stages_and_run_agree(demo, tmp_path):
    cfg = tmp_path / "config.toml"
    text = (EXAMPLES / "mock.toml").read_text().replace("generated/fixture.json",
                                                        (demo / "images/fixture.json").as_posix())
    cfg.write_text(text, encoding="utf-8")
    template = tmp_path / "form"
    key = EXAMPLES / "synthetic/answer-key.json"
    assert main(["template", "--layout", str(EXAMPLES / "synthetic/layout.json"), "--pages",
                 str(demo / "images/blank.png"), "--out", str(template)]) == 0
    common = ["--template", str(template), "--pages", str(demo / "images/student.png")]
    config = ["--config", str(cfg)]
    first, second = tmp_path / "one", tmp_path / "two"
    assert main(["run", *common, "--key", str(key), *config, "--out", str(first)]) == 0
    assert main(["align", *common, "--out", str(second)]) == 0
    assert main(["segment", "--run", str(second)]) == 0
    assert main(["recognize", "--run", str(second), *config]) == 0
    assert main(["grade", "--run", str(second), "--key", str(key), *config]) == 0
    for name in ["recognition/readings.json", "grading/result.json"]:
        one, two = get(first/name), get(second/name)
        assert one.pop("run_id") != two.pop("run_id")
        assert one == two
    assert two["questions"][0]["score"] == "2.5"
    assert two["questions"][1]["status"] == "needs_review"
    assert two["pending"] == 1 and two["total"] is None
    assert main(["grade", "--run", str(first), "--key", str(key), *config,
                 "--out", str(first/"second-grading")]) == 0
    assert get(first/"second-grading/result.json") == get(first/"grading/result.json")
    assert main(["evaluate", "--run", str(first), "--reference", str(EXAMPLES/"reference.json"),
                 "--out", str(tmp_path/"metrics")]) == 0
    metrics = get(tmp_path/"metrics/metrics.json")
    assert (metrics["cer"], metrics["wer"]) == pytest.approx((10/17, 1/4))
    assert metrics["score_mae"] == 0 and metrics["scores_compared"] == 1
    assert not list(first.rglob("raw-*.txt"))
    assert "Su buhar" not in (first/"recognition/events.jsonl").read_text()
    # A different student's manifest cannot be substituted even for identical scanned pages.
    (second/"recognition/readings.json").write_bytes((first/"recognition/readings.json").read_bytes())
    assert main(["grade", "--run", str(second), "--key", str(key), *config,
                 "--out", str(second/"mixed")]) == 1
    assert not (second/"mixed").exists()


def test_perspective_crop_preserves_ink(demo):
    student = load_image(demo/"images/student.png")
    blank = load_image(demo/"images/blank.png")
    h, w = blank.shape[:2]
    src = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    dst = np.float32([[35, 25], [w-40, 40], [w-15, h-25], [20, h-45]])
    forward = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(student, forward, (w, h), borderValue=(255, 255, 255))
    registration = align_page(photo, blank)
    assert registration.error is None
    recovered = cv2.perspectiveTransform(dst[None], np.array(registration.matrix))[0]
    assert np.max(np.linalg.norm(src - recovered, axis=1)) < 6
    rect = Rect(x=62, y=263, width=725, height=218)
    observed, expected = [crop_region(img, rect)[:,:,0] < 180 for img in (registration.image, student)]
    assert (observed & expected).sum() / (observed | expected).sum() > 0.75


def test_failed_page_and_unknown_image(demo, settings, tmp_path):
    page = load_image(demo/"images/student.png")
    white = tmp_path/"white.png"
    save_png(white, np.full_like(page, 255))
    report = pipeline.run(demo/"template", [white], EXAMPLES / "synthetic/answer-key.json", settings, tmp_path/"bad")
    assert report.pending == 2 and all(q.reason == "insufficient_features" for q in report.questions)
    # Keep the printed layout but remove all answers. A fixture cannot supply a score.
    report = pipeline.run(demo/"template", [demo/"images/blank.png"], EXAMPLES / "synthetic/answer-key.json",
                          settings, tmp_path/"unknown")
    assert report.pending == 2 and all(q.reason == "provider_failure" for q in report.questions)


def test_output_and_source_integrity(demo, settings, tmp_path):
    root = tmp_path/"paper"
    with pytest.raises(ValueError):
        pipeline.align(demo/"template", [], root)
    assert not root.exists()
    pipeline.align(demo/"template", [demo/"images/student.png"], root)
    with pytest.raises(FileExistsError):
        pipeline.align(demo/"template", [demo/"images/student.png"], root)
    pipeline.segment(root)
    (root/"segments/crop-0-0.png").write_bytes(b"modified")
    with pytest.raises(ValueError, match="digest"):
        pipeline.recognize(root, settings)
    assert not (root/"recognition").exists()


def test_two_pages_keep_region_order(demo, tmp_path):
    layout = get(EXAMPLES / "synthetic/layout.json")
    layout["pages"].append(dict(layout["pages"][0], id="p2"))
    layout["questions"][0]["answers"].append(dict(layout["questions"][0]["answers"][0], id="a3", page_id="p2"))
    path = tmp_path/"layout.json"
    path.write_text(json.dumps(layout))
    template, root = tmp_path/"template", tmp_path/"paper"
    pipeline.create_template(path, [demo/"images/blank.png"]*2, template)
    pipeline.align(template, [demo/"images/student.png"]*2, root)
    pipeline.segment(root)
    sources = get(root/"segments/segments.json")["questions"][0]["sources"]
    assert [(s["id"], s["page_id"]) for s in sources] == [("a1", "p1"), ("a3", "p2")]


def test_partially_missing_region_is_flagged(demo, tmp_path):
    # Remove a narrow strip containing part of the answer, retaining enough of the page
    # to pass the page-level quality check.
    layout = get(EXAMPLES / "synthetic/layout.json")
    layout["questions"][0]["answers"][0]["rect"]["x"] = 5
    path = tmp_path/"layout.json"
    path.write_text(json.dumps(layout))
    template, root = tmp_path/"template", tmp_path/"paper"
    pipeline.create_template(path, [demo/"images/blank.png"], template)
    clipped = tmp_path/"clipped.png"
    save_png(clipped, load_image(demo/"images/student.png")[:, 25:])
    pipeline.align(template, [clipped], root)
    pipeline.segment(root)
    first, second = get(root/"segments/segments.json")["questions"]
    assert first["error"] == "incomplete_answer_region" and not first["sources"]
    assert second["error"] is None and len(second["sources"]) == 1
