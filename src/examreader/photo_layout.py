"""Validate an ordered set of model-proposed regions and build a single-page Layout."""
from typing import Annotated

from pydantic import Field, TypeAdapter, ValidationError

from .schemas import Layout, Model, Page, Question, Rect, Region

Coordinate = Annotated[int, Field(strict=True, ge=0, le=1000)]
Box = tuple[Coordinate, Coordinate, Coordinate, Coordinate]


class RegionPair(Model):
    prompt: Box
    answer: Box


def parse_region_pairs(raw):
    try:
        return TypeAdapter(list[RegionPair]).validate_json(raw)
    except ValidationError as exc:
        raise ValueError("Beklenen soru ve cevap kutusu biçimi gelmedi") from exc


def layout_from_boxes(raw, exam_id, question_ids, width, height, *, trim_small_overlaps=True):
    pairs = parse_region_pairs(raw)
    if len(pairs) != len(question_ids):
        raise ValueError("Wrong number of questions")

    def rect(box):
        top, left, bottom, right = box
        x, end_x = round(left * width / 1000), round(right * width / 1000)
        y, end_y = round(top * height / 1000), round(bottom * height / 1000)
        return Rect(x=x, y=y, width=end_x-x, height=end_y-y)

    questions = []
    previous_bottom = 0
    overlap_tolerance = height * 0.025 if trim_small_overlaps else 0
    rectangles = [(rect(pair.prompt), rect(pair.answer)) for pair in pairs]
    for index, (question_id, (prompt, answer)) in enumerate(zip(question_ids, rectangles, strict=True)):
        top = max(answer.y, prompt.y + prompt.height)
        bottom = answer.y + answer.height
        if index + 1 < len(rectangles):
            bottom = min(bottom, rectangles[index + 1][0].y)
        if (prompt.y < previous_bottom or top - answer.y > overlap_tolerance
                or answer.y + answer.height - bottom > overlap_tolerance):
            raise ValueError(f"Overlapping regions at question {index + 1}")
        if answer.width < width * 0.10 or bottom - top < height * 0.015:
            raise ValueError(f"Undersized answer at question {index + 1}")
        answer = Rect(x=answer.x, y=top, width=answer.width, height=bottom-top)
        previous_bottom = answer.y + answer.height
        questions.append(Question(id=question_id,
                                  prompts=[Region(id=f"prompt-{len(questions)+1}", page_id="p1", rect=prompt)],
                                  answers=[Region(id=f"answer-{len(questions)+1}", page_id="p1", rect=answer)]))
    return Layout(exam_id=exam_id, pages=[Page(id="p1", width=width, height=height)], questions=questions)


def region_issue(error):
    issue = str(error)
    if issue == "Wrong number of questions":
        return "Soru sayısı cevap anahtarıyla uyuşmadı"
    if issue.startswith(("Overlapping regions at question ", "Undersized answer at question ")):
        position = issue.rsplit(" ", 1)[1]
        reason = "Kutular çakışıyor" if issue.startswith("Overlapping") else "Cevap alanı çok küçük"
        return f"{position}. soru · {reason}"
    return "Kutu biçimi veya koordinatları geçersiz"
