"""Provider extension points and the explicit phase-one factory."""
from pathlib import Path

from ..config import ProviderSettings
from ..storage import read_model
from .base import GradingProvider, RecognitionProvider
from .grading_gemini import GeminiGradingProvider
from .grading_openai import OpenAICompatibleGradingProvider
from .recognition_antigravity import AntigravityRecognitionProvider
from .recognition_gemini import GeminiRecognitionProvider
from .recognition_openai import OpenAICompatibleRecognitionProvider
from .mock import Fixture, MockProvider


def build_provider(settings: ProviderSettings) -> MockProvider:
    if settings.provider != "mock":
        raise ValueError(f"Unsupported provider: {settings.provider}")
    if settings.model != "fixture-v1" or settings.fixture is None:
        raise ValueError("Mock requires model fixture-v1 and a fixture file")
    return MockProvider(read_model(Path(settings.fixture), Fixture))


def build_recognizer(settings: ProviderSettings) -> RecognitionProvider:
    if settings.provider == "antigravity-cli":
        return AntigravityRecognitionProvider(settings)
    if settings.provider == "gemini":
        return GeminiRecognitionProvider(settings)
    if settings.provider == "openai-compatible":
        return OpenAICompatibleRecognitionProvider(settings)
    return build_provider(settings)


def build_image_reader(settings: ProviderSettings):
    """Select a vision adapter for optional layout and student identity reading."""
    if settings.provider in {"gemini", "openai-compatible", "antigravity-cli"}:
        return build_recognizer(settings)
    return None


def build_grader(settings: ProviderSettings) -> GradingProvider:
    if settings.provider == "gemini":
        return GeminiGradingProvider(settings)
    if settings.provider == "openai-compatible":
        return OpenAICompatibleGradingProvider(settings)
    return build_provider(settings)
