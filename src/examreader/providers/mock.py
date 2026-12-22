"""Deterministic synthetic fixture lookup. No inference or network access."""
import hashlib

from ..schemas import Digest, Document, Id, Model, Proposal, Reply, Rubric, Transcript
from .base import ImageInput, ProviderFailure


class FixtureItem(Model):
    question_id: Id
    region_ids: list[Id]
    image_hashes: list[Digest]
    transcript: Transcript
    rubric: Rubric
    proposal: Proposal


class Fixture(Document):
    items: list[FixtureItem]


class MockProvider:
    def __init__(self, fixture: Fixture):
        self.fixture = fixture

    def recognize(self, question_id: str, images: tuple[ImageInput, ...], *,
                  timeout_seconds: float, prompt_images: tuple[ImageInput, ...] = ()) -> Reply:
        hashes = [hashlib.sha256(image.png).hexdigest() for image in images]
        ids = [image.region_id for image in images]
        for item in self.fixture.items:
            if (item.question_id == question_id and item.image_hashes == hashes
                    and item.region_ids == ids):
                return Reply(raw=item.transcript.model_dump_json())
        raise ProviderFailure("Unknown synthetic image")

    def grade(self, rubric: Rubric, student_answer: Transcript, *, source_hashes: tuple[str, ...],
              timeout_seconds: float) -> Reply:
        for item in self.fixture.items:
            if (item.rubric == rubric and item.transcript == student_answer
                    and tuple(item.image_hashes) == source_hashes):
                return Reply(raw=item.proposal.model_dump_json())
        raise ProviderFailure("Unknown synthetic grading example")
