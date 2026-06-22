from __future__ import annotations

import logging
from typing import Optional

from config.settings import Settings, get_settings


logger = logging.getLogger(__name__)


class OpenAIClient:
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

    def complete_text(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        if not self._client:
            return None

        try:
            if hasattr(self._client, "responses"):
                request = {
                    "model": self.settings.openai_model,
                    "input": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if self.settings.openai_model.startswith("gpt-5"):
                    request["reasoning"] = {"effort": "low"}
                    request["text"] = {"verbosity": "low"}
                else:
                    request["temperature"] = 0

                response = self._client.responses.create(
                    **request,
                )
                return self._extract_response_text(response)

            request = {
                "model": self.settings.openai_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if not self.settings.openai_model.startswith("gpt-5"):
                request["temperature"] = 0

            response = self._client.chat.completions.create(**request)
            return response.choices[0].message.content
        except Exception as exc:  # pragma: no cover - depends on live API
            logger.warning("OpenAI completion failed: %s", exc)
            return None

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
