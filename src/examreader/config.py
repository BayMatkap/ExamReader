import os
import tomllib
from pathlib import Path

from pydantic import Field, SecretStr

from .schemas import Model


class ProviderSettings(Model):
    provider: str
    model: str
    thought_level: str | None = None
    fixture: Path | None = None
    endpoint: str | None = None
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=30, gt=0)
    retries: int = Field(default=1, ge=0, le=5)

    def api_key(self) -> SecretStr | None:
        if self.api_key_env is None:
            return None
        value = os.environ.get(self.api_key_env)
        if not value:
            raise ValueError("Configured API key environment variable is missing")
        return SecretStr(value)


class Settings(Model):
    recognition: ProviderSettings
    grading: ProviderSettings
    save_raw: bool = False


def load_settings(path: Path) -> Settings:
    settings = Settings.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    for stage in (settings.recognition, settings.grading):
        if stage.fixture is not None:
            stage.fixture = (path.parent / stage.fixture).resolve()
    return settings
