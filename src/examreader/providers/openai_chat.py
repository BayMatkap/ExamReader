"""Shared transport for OpenAI-compatible Chat Completions."""
import http.client
import json
import urllib.error
from urllib.parse import urlsplit

from ..config import ProviderSettings
from ..schemas import Reply, Usage
from .base import ProviderFailure
from .grading_gemini import HttpRequest, Transport, urllib_transport


class OpenAICompatibleChat:
    def __init__(self, settings: ProviderSettings, *, transport: Transport = urllib_transport):
        endpoint = (settings.endpoint or "").rstrip("/")
        parts = urlsplit(endpoint)
        if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                or parts.query or parts.fragment):
            raise ValueError("OpenAI-compatible chat requires an HTTPS base endpoint")
        key = settings.api_key()
        if key is None:
            raise ValueError("OpenAI-compatible chat requires api_key_env")
        self.url = f"{endpoint}/chat/completions"
        self.key = key
        self.model = settings.model
        self.transport = transport

    def complete_json(self, messages, *, timeout_seconds: float) -> Reply:
        payload = {"model": self.model, "response_format": {"type": "json_object"}, "messages": messages}
        request = HttpRequest(
            self.url, json.dumps(payload, ensure_ascii=True).encode("utf-8"),
            {"Content-Type": "application/json", "Authorization": f"Bearer {self.key.get_secret_value()}"},
        )
        try:
            response = self.transport(request, timeout_seconds)
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise TimeoutError("Chat request timed out") from None
            raise ConnectionError("Chat connection failed") from None
        except TimeoutError:
            raise TimeoutError("Chat request timed out") from None
        except (OSError, http.client.HTTPException):
            raise ConnectionError("Chat connection failed") from None
        if response.status in {408, 429} or 500 <= response.status < 600:
            raise ConnectionError(f"Chat service temporarily unavailable (HTTP {response.status})")
        if response.status != 200:
            raise ProviderFailure(f"Chat request rejected (HTTP {response.status})")
        try:
            envelope = json.loads(response.body)
            content = envelope["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderFailure("Invalid chat response envelope") from None
        if content is not None and not isinstance(content, str):
            raise ProviderFailure("Invalid chat response content")
        usage = envelope.get("usage")
        usage = usage if isinstance(usage, dict) else {}

        def tokens(field):
            value = usage.get(field)
            return value if type(value) is int and value >= 0 else None

        return Reply(raw=content or "", usage=Usage(input_tokens=tokens("prompt_tokens"),
                                                     output_tokens=tokens("completion_tokens")))
