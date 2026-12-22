import pytest

from examreader.photo_layout import layout_from_boxes


def test_normalized_boxes_use_actual_photo_dimensions():
    layout = layout_from_boxes(
        '[{"prompt":[100,100,200,800],"answer":[220,100,450,800]}]',
        "exam", ["q1"], 800, 1200,
    )
    assert layout.questions[0].answers[0].rect.model_dump() == {
        "x": 80, "y": 264, "width": 560, "height": 276,
    }


def test_overlapping_boxes_are_rejected():
    with pytest.raises(ValueError, match="Overlapping"):
        layout_from_boxes(
            '[{"prompt":[100,100,300,800],"answer":[220,100,450,800]}]',
            "exam", ["q1"], 800, 1200,
        )


def test_small_overlap_is_trimmed_at_printed_prompt():
    layout = layout_from_boxes(
        '[{"prompt":[100,100,200,800],"answer":[190,100,450,800]}]',
        "exam", ["q1"], 800, 1200,
    )
    assert layout.questions[0].answers[0].rect.y == 240


def test_manual_review_requires_nonoverlapping_boxes():
    with pytest.raises(ValueError, match="Overlapping regions at question 1"):
        layout_from_boxes(
            '[{"prompt":[100,100,200,800],"answer":[190,100,450,800]}]',
            "exam", ["q1"], 800, 1200, trim_small_overlaps=False,
        )
