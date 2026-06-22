from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Any, Optional

from config.settings import Settings, get_settings


logger = logging.getLogger(__name__)


class OpenAIClient:
    """Lightweight OpenAI client with retries, timeouts, sanitization, and token logging.

    The client keeps the same `complete_text(system_prompt, user_prompt)` signature for compatibility,
    but accepts optional keyword args `request_id` and `prompt_type` for observability.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = None

        if not self.settings.openai_api_key:
            return

        try:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.settings.openai_api_key,
                timeout=self.settings.openai_timeout_seconds,
            )
        except Exception as exc:  # pragma: no cover - depends on optional package/env
            logger.warning("OpenAI client unavailable: %s", exc)
            self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        request_id: Optional[str] = None,
        prompt_type: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> Optional[str]:
        """Complete text via OpenAI with retries and safe logging.

        Returns the raw response text (sanitized) or None on failure.
        """
        if not self._client:
            return None

        # Determine runtime values
        eff_temp = (
            temperature
            if temperature is not None
            else getattr(self.settings, "openai_default_temperature", 0.0)
        )
        eff_timeout = timeout if timeout is not None else getattr(self.settings, "openai_timeout_seconds", 30.0)
        max_retries = getattr(self.settings, "openai_max_retries", 3)
        backoff_base = getattr(self.settings, "openai_backoff_base", 1.0)

        # Safe metadata logging (never include full document text or PII)
        try:
            user_len = len(user_prompt or "")
            system_len = len(system_prompt or "")
        except Exception:
            user_len = system_len = 0

        logger.debug(
            "OpenAI request metadata",
            extra={
                "request_id": request_id,
                "prompt_type": prompt_type,
                "user_chars": user_len,
                "system_chars": system_len,
                "model": self.settings.openai_model,
            },
        )

        # Build calls for Responses API (new) or legacy chat completions
        try:
            if hasattr(self._client, "responses"):
                request: dict[str, Any] = {
                    "model": self.settings.openai_model,
                    "input": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": eff_temp,
                    # timeout is passed on client creation in many SDKs; include at call-time when supported
                }

                def do_call() -> Any:
                    return self._client.responses.create(**request)

                response = self._with_retries(do_call, max_retries, backoff_base, request_id, prompt_type)
                if response is None:
                    return None

                text = self._extract_response_text(response) or ""
                text = self._sanitize_response_text(text)
                usage = self._extract_usage(response)
                logger.debug("OpenAI usage", extra={"usage": usage, "request_id": request_id, "prompt_type": prompt_type})
                return text

            # Legacy chat completions path
            request = {
                "model": self.settings.openai_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": eff_temp,
            }

            def do_chat() -> Any:
                # Some SDKs expose chat.completions.create, others use client.chat.create
                if hasattr(self._client, "chat") and hasattr(self._client.chat, "completions"):
                    return self._client.chat.completions.create(**request)
                # Best-effort: try a common alternative
                return self._client.chat.create(**request)

            response = self._with_retries(do_chat, max_retries, backoff_base, request_id, prompt_type)
            if response is None:
                return None

            # response.choices[0].message.content in many SDKs
            content = None
            try:
                content = response.choices[0].message.content
            except Exception:
                # Fallback to common attributes
                content = getattr(response, "text", None)

            text = self._sanitize_response_text(content or "")
            usage = self._extract_usage(response)
            logger.debug("OpenAI usage", extra={"usage": usage, "request_id": request_id, "prompt_type": prompt_type})
            return text

        except Exception as exc:  # pragma: no cover - live API behavior
            logger.warning("OpenAI completion failed: %s", exc, extra={"request_id": request_id, "prompt_type": prompt_type})
            return None

    def _with_retries(self, func: callable, max_retries: int, backoff_base: float, request_id: Optional[str], prompt_type: Optional[str]) -> Any:
        """Run `func` with retry/backoff on transient OpenAI errors. Returns None on final failure."""
        for attempt in range(1, max_retries + 1):
            try:
                return func()
            except Exception as exc:
                # Detect transient errors conservatively
                transient = False
                code = None
                if hasattr(exc, "status_code"):
                    try:
                        code = int(getattr(exc, "status_code"))
                    except Exception:
                        code = None
                if hasattr(exc, "http_status"):
                    try:
                        code = int(getattr(exc, "http_status"))
                    except Exception:
                        pass

                msg = str(exc).lower()
                if code in (429, 500, 502, 503, 504) or any(t in msg for t in ("rate limit", "429", "503", "502", "timed out", "timeout", "temporarily")):
                    transient = True

                if attempt >= max_retries or not transient:
                    logger.warning(
                        "OpenAI request failed (final): %s",
                        exc,
                        extra={"request_id": request_id, "prompt_type": prompt_type},
                    )
                    return None

                # Exponential backoff with small jitter
                sleep_for = backoff_base * (2 ** (attempt - 1))
                sleep_for = sleep_for + random.random() * (sleep_for * 0.1)
                logger.info(
                    "Transient OpenAI error, retrying in %.1fs (%d/%d): %s",
                    sleep_for,
                    attempt,
                    max_retries,
                    exc,
                    extra={"request_id": request_id, "prompt_type": prompt_type},
                )
                time.sleep(sleep_for)

        return None

    @staticmethod
    def _sanitize_response_text(value: Optional[str]) -> str:
        if not value:
            return ""
        text = str(value).strip()
        # Remove fenced code blocks like ```json ... ``` and leading/trailing fences
        text = re.sub(r"^```(?:json|json\s*)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text, flags=re.IGNORECASE)
        return text.strip()

    @staticmethod
    def _extract_response_text(response: object) -> Optional[str]:
        output_text = getattr(response, "output_text", None)
        if output_text:
            return str(output_text)

        output = getattr(response, "output", None)
        if not output:
            return None

        chunks: list[str] = []
        for item in output:
            for content in getattr(item, "content", []) or []:
                text = getattr(content, "text", None)
                if text:
                    chunks.append(str(text))

        return "\n".join(chunks).strip() or None

    @staticmethod
    def _extract_usage(response: Any) -> dict[str, Any]:
        # Try common shapes for usage info
        usage = None
        try:
            usage = getattr(response, "usage", None)
        except Exception:
            usage = None

        if usage is None and isinstance(response, dict):
            usage = response.get("usage") or response.get("meta") or None

        if usage is None:
            return {}

        # Convert to plain dict if possible
        if isinstance(usage, dict):
            return usage

        result: dict[str, Any] = {}
        for attr in ("prompt_tokens", "completion_tokens", "total_tokens"):
            try:
                result[attr] = getattr(usage, attr, None)
            except Exception:
                result[attr] = None

        return result
