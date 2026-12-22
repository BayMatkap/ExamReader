"""Version 1 contracts. Coordinates use half-open rectangles in blank-page pixels."""
from decimal import Decimal
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Score = Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=4)]
Reason = Annotated[str, Field(min_length=1, pattern=r"\S")]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Document(Model):
    schema_version: Literal[1] = 1


def unique(values):
    sequence = list(values)
    if len(sequence) != len(set(sequence)):
        raise ValueError("Duplicate identifier")


class Rect(Model):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: PositiveInt
    height: PositiveInt


class Page(Model):
    id: Id
    width: PositiveInt
    height: PositiveInt


class Region(Model):
    id: Id
    page_id: Id
    rect: Rect


class Question(Model):
    id: Id
    prompts: list[Region]
    answers: list[Region] = Field(min_length=1)


class Layout(Document):
    schema_version: Literal[1, 2] = 1
    exam_id: Id
    pages: list[Page] = Field(min_length=1)
    questions: list[Question] = Field(min_length=1)
    identity_region: Region | None = None

    @model_validator(mode="after")
    def check_layout(self) -> Self:
        unique(p.id for p in self.pages)
        unique(q.id for q in self.questions)
        pages = {p.id: p for p in self.pages}
        regions = [r for q in self.questions for r in q.prompts + q.answers]
        if self.identity_region:
            if self.identity_region.page_id != self.pages[0].id:
                raise ValueError("Identity region must belong to the first page")
            identity = self.identity_region.rect
            for question in self.questions:
                for answer in question.answers:
                    rect = answer.rect
                    if (answer.page_id == self.identity_region.page_id
                            and max(identity.x, rect.x) < min(identity.x + identity.width, rect.x + rect.width)
                            and max(identity.y, rect.y) < min(identity.y + identity.height, rect.y + rect.height)):
                        raise ValueError("Identity region overlaps an answer")
            regions.append(self.identity_region)
        unique(r.id for r in regions)
        for region in regions:
            page = pages.get(region.page_id)
            r = region.rect
            if not page or r.x + r.width > page.width or r.y + r.height > page.height:
                raise ValueError("Region outside declared page")
        if self.identity_region or any(not question.prompts for question in self.questions):
            self.schema_version = 2
        return self


class Criterion(Model):
    id: Id
    description: Reason
    maximum: Score = Field(gt=0)


class Rubric(Model):
    question_id: Id
    prompt: Reason
    reference: Reason
    maximum: Score = Field(gt=0)
    criteria: list[Criterion] = Field(min_length=1)

    @model_validator(mode="after")
    def check_total(self) -> Self:
        unique(c.id for c in self.criteria)
        if sum(c.maximum for c in self.criteria) != self.maximum:
            raise ValueError("Criterion maxima must sum to question maximum")
        return self


class AnswerKey(Document):
    exam_id: Id
    questions: list[Rubric] = Field(min_length=1)

    @model_validator(mode="after")
    def check_ids(self) -> Self:
        unique(q.question_id for q in self.questions)
        return self


class Source(Region):
    image: str
    sha256: Digest


class Doubt(Model):
    region_id: Id
    excerpt: str
    reason: Reason


class Transcript(Model):
    status: Literal["read", "blank", "uncertain", "unreadable"]
    text: str
    doubts: list[Doubt] = Field(default_factory=list)
    model_confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def check_text(self) -> Self:
        if self.status == "blank" and self.text != "":
            raise ValueError("Blank text must be empty")
        if self.status != "blank" and not self.text.strip():
            raise ValueError("Missing transcript")
        if self.status == "unreadable" and "[okunamadı]" not in self.text:
            raise ValueError("Missing unreadable marker")
        if self.status == "read" and "[okunamadı]" in self.text:
            raise ValueError("Unreadable fragment requires review")
        if self.status in {"uncertain", "unreadable"} and not self.doubts:
            raise ValueError("Doubt annotation required")
        if self.status in {"read", "blank"} and self.doubts:
            raise ValueError("Doubt annotations require review")
        return self


class Award(Model):
    criterion_id: Id
    score: Score
    reason: Reason


class Proposal(Model):
    awards: list[Award]
    reason: Reason
    needs_review: bool


class Paper(Document):
    run_id: UUID
    exam_id: Id


class AlignedPage(Model):
    page_id: Id
    original: str
    original_width: PositiveInt
    original_height: PositiveInt
    aligned: str | None
    matrix: list[list[float]] | None
    diagnostics: dict[str, float]
    error: str | None

    @model_validator(mode="after")
    def check_transform(self) -> Self:
        if self.error is None:
            if not self.aligned or self.matrix is None:
                raise ValueError("Aligned image and transform required")
            if len(self.matrix) != 3 or any(len(row) != 3 for row in self.matrix):
                raise ValueError("Expected a 3x3 transform")
        elif self.aligned is not None or self.matrix is not None:
            raise ValueError("Failed alignment cannot supply an image or transform")
        return self


class Alignment(Paper):
    pages: list[AlignedPage]


class Crops(Model):
    question_id: Id
    sources: list[Source]
    error: str | None = None


class Segments(Paper):
    questions: list[Crops]


class Reading(Crops):
    transcript: Transcript | None

    @model_validator(mode="after")
    def check_reading(self) -> Self:
        if (self.error is None) != (self.transcript is not None):
            raise ValueError("Expected either a transcript or an error")
        if self.transcript:
            ids = {s.id for s in self.sources}
            if any(d.region_id not in ids or not d.excerpt or d.excerpt not in self.transcript.text
                   for d in self.transcript.doubts):
                raise ValueError("Unlinked uncertainty annotation")
        return self


class Readings(Paper):
    provider: str
    model: str
    questions: list[Reading]


class Grade(Model):
    question_id: Id
    maximum: Score
    score: Score | None
    status: Literal["graded", "needs_review"]
    reason: Reason
    awards: list[Award] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_score(self) -> Self:
        unique(a.criterion_id for a in self.awards)
        if (self.status == "graded") != (self.score is not None):
            raise ValueError("Score and review status disagree")
        proposed = sum(a.score for a in self.awards)
        if proposed > self.maximum or (self.score is not None and self.score != proposed):
            raise ValueError("Score and criterion awards disagree")
        return self


class Report(Paper):
    provider: str
    model: str
    readings_file: str
    questions: list[Grade]
    maximum: Decimal
    total: Decimal | None
    pending: int = Field(ge=0)

    @model_validator(mode="after")
    def check_totals(self) -> Self:
        unique(q.question_id for q in self.questions)
        pending = sum(q.score is None for q in self.questions)
        total = None if pending else sum(q.score for q in self.questions)
        if (self.pending != pending or self.total != total or
                self.maximum != sum(q.maximum for q in self.questions)):
            raise ValueError("Report totals disagree with questions")
        return self


class Usage(Model):
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost_usd: Decimal | None = Field(default=None, ge=0)


class Reply(Model):
    raw: str
    usage: Usage = Field(default_factory=Usage)
