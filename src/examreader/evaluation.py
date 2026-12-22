"""Micro-averaged edit rates. Score error excludes pending grades and reports coverage."""
from decimal import Decimal
from uuid import UUID

from pydantic import Field

from .schemas import Document, Id, Model, Readings, Report, Score


class ReferenceAnswer(Model):
    text: str | None = None
    teacher_score: Score | None = None


class Reference(Document):
    exam_id: Id
    run_id: UUID | None = None
    questions: dict[Id, ReferenceAnswer] = Field(min_length=1)


def edit_distance(left, right) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j]+1, current[j-1]+1, previous[j-1]+(a != b)))
        previous = current
    return previous[-1]


def evaluate(readings: Readings, report: Report, reference: Reference) -> dict:
    if (readings.run_id, readings.exam_id) != (report.run_id, report.exam_id):
        raise ValueError("Readings and grades belong to different papers")
    if reference.exam_id != report.exam_id or reference.run_id not in {None, report.run_id}:
        raise ValueError("Reference does not match paper")
    transcripts = {q.question_id: q.transcript for q in readings.questions}
    grades = {q.question_id: q for q in report.questions}
    if set(grades) != set(transcripts) or not reference.questions.keys() <= grades.keys():
        raise ValueError("Reference or report contains mismatched questions")
    char_errors = word_errors = chars = words = compared = text_refs = score_refs = 0
    absolute_errors = []
    for question_id, expected in reference.questions.items():
        transcript = transcripts[question_id]
        if expected.text is not None:
            text_refs += 1
            if transcript is not None:
                compared += 1
                char_errors += edit_distance(expected.text, transcript.text)
                word_errors += edit_distance(expected.text.split(), transcript.text.split())
                chars += len(expected.text)
                words += len(expected.text.split())
        if expected.teacher_score is not None:
            score_refs += 1
            grade = grades[question_id]
            if expected.teacher_score > grade.maximum:
                raise ValueError("Teacher score exceeds maximum")
            if grade.score is not None:
                absolute_errors.append(abs(expected.teacher_score - grade.score))
    return dict(cer=char_errors/chars if chars else None, wer=word_errors/words if words else None,
                character_edits=char_errors, reference_characters=chars, word_edits=word_errors,
                reference_words=words, text_compared=compared, text_references=text_refs,
                score_mae=float(sum(absolute_errors, Decimal(0))/len(absolute_errors)) if absolute_errors else None,
                scores_compared=len(absolute_errors), score_references=score_refs, pending_grades=report.pending)
