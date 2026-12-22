"""Synthetic checks for layout_detection. The IoU threshold below applies to controlled
synthetic pages only; it says nothing about success on real exam papers."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from examreader.capture import save_png
from examreader.layout_detection import LayoutProposal, draw_review, propose_layout, rect_iou
from examreader.pipeline import create_template
from examreader.schemas import Layout, Rect
from examreader.storage import read_model, write_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
INK = (30, 30, 30)
MIN_IOU = 0.8


def text(image, label, xy, scale=0.7):
    cv2.putText(image, label, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, INK, 2, cv2.LINE_AA)


def frame(image, x, y, width, height):
    cv2.rectangle(image, (x, y), (x + width, y + height), INK, 2)


def white():
    return np.full((1100, 850, 3), 255, np.uint8)


def demo_page():
    """Same printed content as examples/make_demo.py: header, two prompts, two frames, marks."""
    page = white()
    text(page, "FEN BILIMLERI", (56, 90), 1.25)
    text(page, "ExamReader / sentetik form A", (56, 132))
    text(page, "01   Buharlasmayi aciklayiniz.", (60, 225))
    text(page, "02   Donmaya bir ornek veriniz.", (60, 645))
    text(page, "Form A - Fen / Sayfa 1", (515, 1035))
    for top in (256, 676):
        frame(page, 55, top, 740, 232)
    rng = np.random.default_rng(524)
    for x, y in [(55, 45), (747, 45), (55, 970), (747, 970)]:
        for row, col in zip(*np.where(rng.integers(0, 2, (7, 7))), strict=True):
            a, b = x + 5 * int(col), y + 5 * int(row)
            cv2.rectangle(page, (a, b), (a + 4, b + 4), INK, -1)
    return page


def second_page():
    page = white()
    text(page, "FEN BILIMLERI - 2", (56, 90), 1.0)
    text(page, "03   Erimeyi tanimlayiniz.", (60, 325))
    frame(page, 55, 356, 740, 300)
    return page


def ruled_page():
    page = white()
    text(page, "01   Fotosentezi aciklayiniz.", (60, 225))
    for k in range(6):
        cv2.line(page, (60, 300 + 36 * k), (790, 300 + 36 * k), INK, 1)
    return page


def best_iou(proposal, expected: Rect) -> float:
    answers = [r for q in proposal.layout.questions for r in q.answers]
    return max(rect_iou(r.rect, expected) for r in answers)


def assert_withheld(proposal):
    # A proposal with open questions never carries a (partial) layout.
    assert proposal.layout is None and proposal.issues


def codes(proposal):
    return [i.code for i in proposal.issues]


def test_framed_form_reproduces_known_answers():
    proposal = propose_layout([demo_page()], "fen-demo")
    assert proposal.issues == [] and proposal.layout is not None
    expected = read_model(EXAMPLES / "synthetic/layout.json", Layout)
    assert [q.id for q in proposal.layout.questions] == ["q1", "q2"]
    for question in expected.questions:
        assert best_iou(proposal, question.answers[0].rect) >= MIN_IOU
    for question in proposal.layout.questions:
        prompt, answer = question.prompts[0].rect, question.answers[0].rect
        assert prompt.y + prompt.height <= answer.y
    Layout.model_validate(proposal.layout.model_dump(mode="json"))
    assert [m.prompt_gap for m in proposal.matches] == pytest.approx([25, 25], abs=4)
    json.dumps(proposal.model_dump(mode="json"))


def test_layout_file_is_accepted_by_template_command(tmp_path):
    page = demo_page()
    proposal = propose_layout([page], "fen-demo")
    save_png(tmp_path / "blank.png", page)
    write_json(tmp_path / "layout.json", proposal.layout)
    assert read_model(tmp_path / "layout.json", Layout) == proposal.layout
    create_template(tmp_path / "layout.json", [tmp_path / "blank.png"], tmp_path / "form")
    assert (tmp_path / "form/layout.json").exists() and (tmp_path / "form/preview-0.png").exists()


def test_ids_are_stable_across_runs():
    first = propose_layout([demo_page(), second_page()], "fen-demo")
    second = propose_layout([demo_page().copy(), second_page().copy()], "fen-demo")
    assert first.model_dump() == second.model_dump()
    assert [r.id for q in first.layout.questions for r in q.prompts + q.answers] == [
        "q1-prompt", "a1", "q2-prompt", "a2", "q3-prompt", "a3"]


def test_two_pages_keep_page_order_and_pairing():
    proposal = propose_layout([demo_page(), second_page()], "fen-demo")
    assert proposal.layout is not None
    assert [(q.id, q.answers[0].page_id) for q in proposal.layout.questions] == [
        ("q1", "p1"), ("q2", "p1"), ("q3", "p2")]
    assert [p.id for p in proposal.layout.pages] == ["p1", "p2"]
    assert best_iou(proposal, Rect(x=62, y=363, width=726, height=286)) >= MIN_IOU


def test_ruled_area_uses_one_spacing_above_first_rule():
    proposal = propose_layout([ruled_page()], "fen-demo")
    assert proposal.layout is not None
    # Expected rectangle follows the documented convention for ruled areas.
    assert best_iou(proposal, Rect(x=60, y=264, width=731, height=217)) >= MIN_IOU
    kinds = {c.kind for c in proposal.candidates if c.status == "matched"}
    assert kinds == {"ruled_area", "text_block"}


def test_page_without_frames_or_rules_is_ambiguous():
    page = white()
    text(page, "01   Buharlasmayi aciklayiniz.", (60, 225))
    text(page, "02   Donmaya bir ornek veriniz.", (60, 645))
    proposal = propose_layout([page], "fen-demo")
    assert_withheld(proposal)
    assert codes(proposal) == ["no_answer_evidence"]
    blocks = [c for c in proposal.candidates if c.kind == "text_block"]
    assert len(blocks) == 2 and all(c.status == "uncertain" for c in blocks)
    assert set(proposal.issues[0].candidate_ids) == {c.id for c in blocks}


def test_blank_page_is_reported_not_guessed():
    proposal = propose_layout([white()], "fen-demo")
    assert_withheld(proposal)
    assert codes(proposal) == ["blank_page"] and proposal.candidates == []
    assert proposal.issues[0].page_id == "p1"


def test_one_bad_page_withholds_whole_layout_but_keeps_matches():
    proposal = propose_layout([demo_page(), white()], "fen-demo")
    assert_withheld(proposal)
    assert [(i.code, i.page_id) for i in proposal.issues] == [("blank_page", "p2")]
    assert [m.question_id for m in proposal.matches] == ["q1", "q2"]


def test_missing_prompt_reaches_teacher_review():
    page = white()
    text(page, "01   Buharlasmayi aciklayiniz.", (60, 225))
    frame(page, 55, 256, 740, 232)
    frame(page, 55, 560, 740, 232)  # printed prompt missing above this frame
    proposal = propose_layout([page], "fen-demo")
    assert_withheld(proposal)
    issue = proposal.issues[0]
    assert issue.code == "answer_without_prompt" and issue.page_id == "p1"
    flagged = {c.id: c for c in proposal.candidates}[issue.candidate_ids[0]]
    assert flagged.status == "uncertain" and flagged.kind == "frame"
    assert [m.question_id for m in proposal.matches] == ["q1"]
    overlay = draw_review(page, proposal, "p1")
    assert overlay.shape == page.shape and not np.array_equal(overlay, page)
    r = flagged.rect
    assert tuple(overlay[r.y, r.x + 20]) == (0, 140, 255)


def test_first_answer_without_prompt_on_later_page_may_continue_previous_page():
    page = white()
    text(page, "FEN BILIMLERI - 2", (56, 90), 1.0)
    frame(page, 55, 150, 740, 400)
    proposal = propose_layout([demo_page(), page], "fen-demo")
    assert_withheld(proposal)
    issue = proposal.issues[0]
    assert (issue.code, issue.page_id) == ("answer_without_prompt", "p2")
    assert "previous page" in issue.message


def test_extra_printed_block_is_not_silently_merged_into_a_prompt():
    page = white()
    text(page, "01   Buharlasmayi aciklayiniz.", (60, 225))
    frame(page, 55, 256, 740, 232)
    text(page, "Ek bilgi: tabloyu dikkatle okuyunuz.", (60, 540))
    text(page, "02   Donmaya bir ornek veriniz.", (60, 645))
    frame(page, 55, 676, 740, 232)
    proposal = propose_layout([page], "fen-demo")
    assert_withheld(proposal)
    assert codes(proposal) == ["unattributed_text"]
    extra = {c.id: c for c in proposal.candidates}[proposal.issues[0].candidate_ids[0]]
    assert extra.status == "uncertain" and 500 < extra.rect.y < 560


def test_printed_text_below_last_answer_is_reported():
    page = demo_page()
    text(page, "03   Bu soru icin cevap alani cizilmemis.", (60, 950))
    proposal = propose_layout([page], "fen-demo")
    assert_withheld(proposal)
    assert codes(proposal) == ["text_without_answer_area"]


def test_side_by_side_frames_are_reported_as_columns():
    page = white()
    text(page, "01   Sol sutun sorusu", (60, 270))
    text(page, "02   Sag sutun sorusu", (440, 270))
    frame(page, 55, 300, 360, 220)
    frame(page, 435, 300, 360, 220)
    proposal = propose_layout([page], "fen-demo")
    assert_withheld(proposal)
    assert codes(proposal) == ["multi_column_suspected"]
    assert len(proposal.issues[0].candidate_ids) == 2


def test_frame_with_missing_side_is_not_accepted():
    page = white()
    text(page, "01   Buharlasmayi aciklayiniz.", (60, 225))
    for a, b in [((55, 256), (795, 256)), ((55, 256), (55, 488)), ((795, 256), (795, 488))]:
        cv2.line(page, a, b, INK, 2)
    proposal = propose_layout([page], "fen-demo")
    assert_withheld(proposal)
    assert "incomplete_frame" in codes(proposal)


def test_frame_that_contains_printed_text_is_flagged():
    page = white()
    frame(page, 55, 256, 740, 232)
    for k in range(4):
        text(page, "Asagidaki tabloyu inceleyip sorulari yanitlayiniz lutfen.", (70, 300 + 40 * k))
    text(page, "01   Buharlasmayi aciklayiniz.", (60, 225))
    proposal = propose_layout([page], "fen-demo")
    assert_withheld(proposal)
    assert "printed_text_in_frame" in codes(proposal)


@pytest.mark.parametrize("quality", [90, 60, 40])
def test_jpeg_preserves_frame_interiors(quality):
    success, encoded = cv2.imencode(".jpg", demo_page(), [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert success
    page = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    proposal = propose_layout([page], "fen-demo")
    assert proposal.issues == [] and proposal.layout is not None
    expected = read_model(EXAMPLES / "synthetic/layout.json", Layout)
    for question in expected.questions:
        assert best_iou(proposal, question.answers[0].rect) >= MIN_IOU


@pytest.mark.parametrize("kernel_size", [3, 7])
def test_blur_preserves_frame_interiors(kernel_size):
    page = cv2.GaussianBlur(demo_page(), (kernel_size, kernel_size), 0)
    proposal = propose_layout([page], "fen-demo")
    assert proposal.issues == [] and proposal.layout is not None
    expected = read_model(EXAMPLES / "synthetic/layout.json", Layout)
    for question in expected.questions:
        assert best_iou(proposal, question.answers[0].rect) >= MIN_IOU


def test_true_frame_divider_still_requires_review():
    page = demo_page()
    cv2.line(page, (425, 676), (425, 908), INK, 2)
    success, encoded = cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 60])
    assert success
    proposal = propose_layout([cv2.imdecode(encoded, cv2.IMREAD_COLOR)], "fen-demo")
    assert_withheld(proposal)
    assert "divided_frame" in codes(proposal)


def test_proposal_round_trip_enforces_issue_guard():
    proposal = propose_layout([demo_page(), white()], "fen-demo")
    assert LayoutProposal.model_validate_json(proposal.model_dump_json()) == proposal
    data = proposal.model_dump()
    data["issues"] = []
    with pytest.raises(ValueError, match="no issue remains"):
        LayoutProposal.model_validate(data)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        propose_layout([], "fen-demo")
    with pytest.raises(ValueError):
        propose_layout([demo_page()], "not valid")
    with pytest.raises(ValueError):
        propose_layout([demo_page().astype(np.float32)], "fen-demo")
    with pytest.raises(ValueError):
        propose_layout([np.full((50, 50, 3), 255, np.uint8)], "fen-demo")
    with pytest.raises(ValueError):
        draw_review(demo_page(), propose_layout([demo_page()], "fen-demo"), "p9")


def test_rect_iou():
    a = Rect(x=0, y=0, width=10, height=10)
    assert rect_iou(a, a) == 1.0
    assert rect_iou(a, Rect(x=10, y=0, width=5, height=5)) == 0.0
    assert rect_iou(a, Rect(x=5, y=0, width=10, height=10)) == 50 / 150
