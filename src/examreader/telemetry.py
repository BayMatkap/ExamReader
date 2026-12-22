"""Keep operational events free of prompts, transcripts and provider error bodies."""
import json
import time
from pathlib import Path

from pydantic import ValidationError

from .config import ProviderSettings
from .providers.base import ProviderFailure
from .storage import write_json


class Audit:
    def __init__(self, folder: Path, settings: ProviderSettings, save_raw: bool, progress=None):
        self.folder = folder
        self.settings = settings
        self.save_raw = save_raw
        self.progress = progress

    def invoke(self, index, question_id, request, validate):
        for attempt in range(1, self.settings.retries + 2):
            if self.progress:
                self.progress(f"{question_id} · {self.settings.model} · İstek {attempt} gönderiliyor")
            started = time.perf_counter()
            reply = None
            value = None
            error = None
            retryable = False
            try:
                reply = request()
                value = validate(reply.raw)
            except TimeoutError:
                error, retryable = "timeout", True
            except ConnectionError:
                error, retryable = "connection_error", True
            except (ValidationError, ValueError):
                error, retryable = "invalid_output", True
            except ProviderFailure:
                error = "provider_failure"
            retry = retryable and attempt <= self.settings.retries
            event = dict(question_id=question_id, attempt=attempt, provider=self.settings.provider,
                         model=self.settings.model, elapsed_seconds=time.perf_counter()-started,
                         error=error, retry=retry, usage=reply.usage.model_dump(mode="json") if reply else None)
            if self.save_raw and reply is not None:
                raw_path = self.folder / f"raw-{index}-{attempt}.txt"
                raw_path.write_bytes(reply.raw.encode("utf-8"))
                event["raw_file"] = raw_path.name
            if error is None:
                validated_path = self.folder / f"validated-{index}.json"
                write_json(validated_path, value)
                event["validated_file"] = validated_path.name
            with (self.folder / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
            if not retry:
                if self.progress:
                    self.progress(f"{question_id} · {error or 'Yanıt doğrulandı'} · {event['elapsed_seconds']:.1f} sn")
                return value, error
            if self.progress:
                self.progress(f"{question_id} · {error} · Yeniden deneniyor")
        raise AssertionError("Unreachable retry state")
