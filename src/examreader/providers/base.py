"""Adapters implement native I/O deadlines and start each request without chat history."""
from dataclasses import dataclass
from typing import Protocol

from ..schemas import Reply, Rubric, Transcript


@dataclass(frozen=True)
class ImageInput:
    region_id: str
    png: bytes


class RecognitionProvider(Protocol):
    def recognize(self, question_id: str, images: tuple[ImageInput, ...], *,
                  timeout_seconds: float, prompt_images: tuple[ImageInput, ...] = ()) -> Reply: ...


class GradingProvider(Protocol):
    def grade(self, rubric: Rubric, student_answer: Transcript, *, source_hashes: tuple[str, ...],
              timeout_seconds: float) -> Reply: ...


class ProviderFailure(Exception):
    """Permanent provider failure. Its message is never included in the normal log."""
