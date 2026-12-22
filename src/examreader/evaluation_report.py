"""Aggregate paired teacher references by exam and question, without exporting answers."""
import json
from dataclasses import asdict, dataclass
from decimal import Decimal

from .evaluation import Reference, edit_distance
from .schemas import Readings, Report, Usage
from .storage import read_model


@dataclass
class Counts:
    answers: int = 0
    pending: int = 0
    text_references: int = 0
    text_compared: int = 0
    character_edits: int = 0
    reference_characters: int = 0
    word_edits: int = 0
    reference_words: int = 0
    score_references: int = 0
    scores_compared: int = 0
    absolute_error: Decimal = Decimal(0)
    signed_error: Decimal = Decimal(0)

    def add(self, transcript, grade, expected):
        self.answers += 1
        self.pending += grade.score is None
        if expected is None:
            return
        if expected.text is not None:
            self.text_references += 1
            if transcript is not None:
                self.text_compared += 1
                self.character_edits += edit_distance(expected.text, transcript.text)
                self.reference_characters += len(expected.text)
                words = expected.text.split()
                self.word_edits += edit_distance(words, transcript.text.split())
                self.reference_words += len(words)
        if expected.teacher_score is not None:
            if expected.teacher_score > grade.maximum:
                raise ValueError("Teacher score exceeds maximum")
            self.score_references += 1
            if grade.score is not None:
                self.scores_compared += 1
                difference = grade.score - expected.teacher_score
                self.absolute_error += abs(difference)
                self.signed_error += difference

    def metrics(self):
        result = asdict(self)
        absolute = result.pop("absolute_error")
        signed = result.pop("signed_error")
        def ratio(value, denominator):
            return float(value / denominator) if denominator else None
        result.update(cer=ratio(self.character_edits, self.reference_characters),
                      wer=ratio(self.word_edits, self.reference_words),
                      score_mae=ratio(absolute, self.scores_compared),
                      mean_signed_error=ratio(signed, self.scores_compared),
                      review_rate=ratio(self.pending, self.answers),
                      missing_text_pairs=self.answers-self.text_compared,
                      missing_score_pairs=self.answers-self.scores_compared)
        return result


def summarize(papers):
    groups = {}
    total = Counts()
    seen = set()
    for readings, report, reference in papers:
        if readings.run_id != report.run_id or reference.run_id != report.run_id:
            raise ValueError("Each reference and reading must match its paper run_id")
        if report.run_id in seen:
            raise ValueError("Duplicate paper run_id")
        seen.add(report.run_id)
        if readings.exam_id != report.exam_id or reference.exam_id != report.exam_id:
            raise ValueError("Exam IDs differ")
        transcripts = {q.question_id: q.transcript for q in readings.questions}
        ids = {q.question_id for q in report.questions}
        if ids != transcripts.keys() or len(transcripts) != len(readings.questions) or not reference.questions.keys() <= ids:
            raise ValueError("Question IDs differ")
        for grade in report.questions:
            group = groups.setdefault((report.exam_id, grade.question_id), Counts())
            item = transcripts[grade.question_id], grade, reference.questions.get(grade.question_id)
            group.add(*item)
            total.add(*item)
    return dict(schema_version=1, papers=len(seen), overall=total.metrics(),
                questions=[dict(exam_id=e, question_id=q, **counts.metrics())
                           for (e,q), counts in sorted(groups.items())])


def stage_usage(folder):
    values = {key: [] for key in ("input_tokens", "output_tokens", "cost_usd")}
    attempts = 0
    events = folder / "events.jsonl"
    if events.exists():
        for line in events.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            attempts += 1
            usage = Usage.model_validate(event.get("usage") or {})
            for key, reported in values.items():
                value = getattr(usage, key)
                if value is not None:
                    reported.append(value)
    return dict(attempts=attempts, **{key: {"reported_attempts": len(numbers),
                "reported_sum": float(sum(numbers)) if key == "cost_usd" and numbers else
                sum(numbers) if numbers else None} for key, numbers in values.items()})


def report_files(pairs):
    operations = []
    def papers():
        for root, reference_path in pairs:
            readings = read_model(root / "recognition/readings.json", Readings)
            report = read_model(root / "grading/result.json", Report)
            yield readings, report, read_model(reference_path, Reference)
            times = {name: json.loads((root / path).read_text(encoding="utf-8"))["elapsed_seconds"]
                     for name, path in (("align", "stage.json"), ("segment", "segments/stage.json"),
                                        ("recognize", "recognition/stage.json"), ("grade", "grading/stage.json"))}
            operations.append(dict(run_id=str(report.run_id), elapsed_seconds=times,
                recognition=dict(provider=readings.provider, model=readings.model, **stage_usage(root/"recognition")),
                grading=dict(provider=report.provider, model=report.model, **stage_usage(root/"grading"))))
    result = summarize(papers())
    result["operations"] = operations
    return result
