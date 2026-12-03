"""Small TAMU API helper reused from the PA1/PA2 style."""

from __future__ import annotations

import getpass
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Iterator

TAMU_BASE_URL = "https://chat.tamu.ai/api"
TAMU_MODEL = "protected.Claude Sonnet 4.5"
TAMU_MAX_TOKENS = 16384


class BudgetExceededError(RuntimeError):
    """The gateway refused the request because the daily budget is exhausted."""


class ProviderResponseError(RuntimeError):
    """The gateway returned a non-model response or an unexpected shape."""


def _first_env(*names: str) -> str:
    """Return the first non-empty environment variable from a short list."""
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def normalize_cf_cookie(raw: str) -> str:
    """Accept either a bare eyJ token or a copied CF_Authorization cookie."""
    raw = raw.strip().strip('"').strip("'")
    if raw.lower().startswith("cookie:"):
        raw = raw.split(":", 1)[1].strip()
    match = re.search(r"CF_Authorization=([^;\s]+)", raw)
    token = match.group(1) if match else raw
    if not token.startswith("eyJ"):
        raise RuntimeError(
            "Cloudflare cookie should be eyJ... or CF_Authorization=eyJ..."
        )
    return f"CF_Authorization={token}"


def strip_thinking(text: str) -> str:
    """Remove hidden thinking blocks if a gateway exposes them."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def sse_events(response: str) -> Iterator[dict[str, Any]]:
    """Yield JSON events from TAMU's string-wrapped SSE response shape."""
    for line in response.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            yield event


def response_field(response: Any, field: str) -> Any:
    """Read a response field from normal objects, dicts, or TAMU SSE strings."""
    if isinstance(response, str):
        value = None
        for event in sse_events(response):
            if event.get(field) is not None:
                value = event[field]
        return value
    if isinstance(response, dict):
        return response.get(field)
    return getattr(response, field, None)


def is_gateway_error_text(text: str) -> bool:
    """Recognize HTML/sign-in text that TAMU can return as a plain string."""
    lower_text = text.lower()
    return (
        "<!doctype html" in lower_text
        or "<html" in lower_text
        or "cloudflare access" in lower_text
        or ("sign in" in lower_text and "cloudflare" in lower_text)
    )


def visible_content(response: Any) -> str:
    """Return visible model text from OpenAI objects, dicts, or TAMU strings."""
    error = response_field(response, "error")
    if error is not None:
        if isinstance(error, dict):
            message = str(error.get("message", error))
            if error.get("type") == "budget_exceeded":
                raise BudgetExceededError(message)
        else:
            message = str(error)
        raise ProviderResponseError(message)

    if isinstance(response, str):
        if is_gateway_error_text(response):
            raise ProviderResponseError(
                "TAMU gateway returned a Cloudflare/sign-in page instead of a model response. "
                "Refresh the CF cookie and resume the run."
            )
        if response.lstrip().startswith("data:"):
            pieces = []
            for event in sse_events(response):
                for choice in event.get("choices", []):
                    text = choice.get("delta", {}).get("content")
                    if isinstance(text, str):
                        pieces.append(text)
            if pieces:
                response = "".join(pieces)
        text = response
    elif isinstance(response, dict):
        text = response["choices"][0]["message"]["content"]
    else:
        text = response.choices[0].message.content

    text = strip_thinking(text or "")
    if "budget exceeded" in text.lower():
        raise BudgetExceededError(text)
    return text


def token_usage(response: Any) -> dict[str, int | None] | None:
    """Return reported token counts, or None when TAMU omits usage."""
    usage = response_field(response, "usage")
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    if isinstance(usage, dict):
        return {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        }
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def chat_result_from_response(response: Any, fallback_model: str) -> dict[str, Any]:
    """Convert normal OpenAI responses or plain TAMU strings into one shape."""
    if not isinstance(response, (str, dict)) and not hasattr(response, "choices"):
        raise ProviderResponseError(
            f"TAMU gateway returned unexpected response type: {type(response).__name__}"
        )

    return {
        "response": visible_content(response),
        "model": response_field(response, "model") or fallback_model,
        "usage": token_usage(response),
    }


@dataclass
class TamuClient:
    """Tiny wrapper around TAMU's OpenAI-compatible gateway."""

    delay_seconds: float = 1.0
    model: str = TAMU_MODEL
    temperature: float = 1.0
    max_tokens: int = TAMU_MAX_TOKENS

    def __post_init__(self) -> None:
        """Create the OpenAI-compatible client after reading credentials."""
        from openai import OpenAI

        key = _first_env("TAMU_API_KEY", "TAMU_COURSE_API_KEY") or getpass.getpass(
            "TAMU API key: "
        )
        cookie = _first_env(
            "CF_COOKIE",
            "CF_AUTHORIZATION",
            "TAMU_CF_AUTH_KEY",
        ) or getpass.getpass("CF_Authorization cookie: ")
        self.client = OpenAI(
            api_key=key,
            base_url=os.environ.get("TAMU_BASE_URL", TAMU_BASE_URL),
            default_headers={"Cookie": normalize_cf_cookie(cookie)},
            max_retries=0,
            timeout=120,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self.client.close()

    def chat(
        self, system_prompt: str, user_prompt: str, *, temperature: float | None = None
    ) -> dict[str, Any]:
        """Run one stateless two-message chat request and return safe metadata."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature if temperature is None else temperature,
                max_tokens=self.max_tokens,
                stream=False,
            )
            return chat_result_from_response(response, self.model)
        finally:
            if self.delay_seconds:
                time.sleep(self.delay_seconds)


def read_json(path):
    """Read a JSON file with UTF-8 encoding."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, data) -> None:
    """Write JSON through a temporary file so interrupted writes are safer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")
    tmp.replace(path)
