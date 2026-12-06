"""
ResearchX Google Gemini AI Engine.

Provides a single, clean integration with the official Google Gen AI Python SDK
(`google-genai`). Implements startup configuration validation, timeouts,
exponential backoff retries, strict JSON generation with correction retry,
and explicit error reporting without fake local fallback responses.
"""

import json
import re
import time
from typing import Any, Dict, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app import config


class GeminiAPIError(Exception):
    """Structured error raised when Gemini cannot fulfill a request."""

    def __init__(self, code: str, message: str, status_code: int = 502):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class GeminiEngine:
    """Wrapper around the official google-genai Client for text and JSON generation."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        max_retries: Optional[int] = None,
    ):
        self.api_key = (api_key if api_key is not None else config.GEMINI_API_KEY).strip()
        self.model_name = (model_name or config.GEMINI_MODEL).strip()
        self.timeout_seconds = timeout_seconds or config.GEMINI_TIMEOUT_SECONDS
        self.max_retries = max_retries or config.GEMINI_MAX_RETRIES
        self._client: Optional[genai.Client] = None

    def is_configured(self) -> bool:
        """Returns True if a non-placeholder Gemini API key and model are configured."""
        return bool(self.api_key and self.api_key != "YOUR_NEW_GEMINI_API_KEY" and self.model_name)

    def validate_startup(self, check_remote: bool = True) -> Dict[str, Any]:
        """
        Validates API key presence and verifies that the configured Gemini model
        is actually available via the SDK without logging or exposing the API key.
        """
        if not self.is_configured():
            return {
                "configured": False,
                "model": self.model_name,
                "model_available": False,
                "status": "MISSING_API_KEY",
                "message": "GEMINI_API_KEY is missing or placeholder in .env.",
            }
        if not check_remote:
            return {
                "configured": True,
                "model": self.model_name,
                "model_available": None,
                "status": "KEY_PRESENT",
                "message": "Gemini API key configured.",
            }
        try:
            client = self._get_client()
            model_info = client.models.get(model=self.model_name)
            return {
                "configured": True,
                "model": getattr(model_info, "name", self.model_name),
                "model_available": True,
                "status": "READY",
                "message": f"Verified Gemini model '{self.model_name}' is available.",
            }
        except Exception as exc:
            mapped = self._map_api_error(exc)
            return {
                "configured": True,
                "model": self.model_name,
                "model_available": False,
                "status": mapped.code,
                "message": mapped.message,
            }

    def _get_client(self) -> genai.Client:
        """Lazily initializes the google-genai Client with HTTP timeout options."""
        if not self.is_configured():
            raise GeminiAPIError(
                code="MISSING_API_KEY",
                message="Gemini API key is not configured. Set GEMINI_API_KEY in your .env file and restart the server.",
                status_code=503,
            )
        if self._client is None:
            http_options = types.HttpOptions(timeout=int(self.timeout_seconds * 1000))
            self._client = genai.Client(api_key=self.api_key, http_options=http_options)
        return self._client

    def reset_client(self, api_key: Optional[str] = None, model_name: Optional[str] = None) -> None:
        """Resets cached client instance (useful for testing credential updates)."""
        if api_key is not None:
            self.api_key = api_key.strip()
        if model_name is not None:
            self.model_name = model_name.strip()
        self._client = None

    def _map_api_error(self, exc: Exception) -> GeminiAPIError:
        """Converts SDK or transport exceptions into safe, actionable GeminiAPIError objects."""
        raw_msg = str(exc)
        # Never accidentally echo an API key in logs or user messages
        if self.api_key and self.api_key in raw_msg:
            raw_msg = raw_msg.replace(self.api_key, "[REDACTED]")
        lower_msg = raw_msg.lower()

        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None) or 500
            if code in (401, 403) or "api key not valid" in lower_msg or "permission_denied" in lower_msg:
                return GeminiAPIError(
                    code="INVALID_API_KEY",
                    message="Invalid or unauthorized Gemini API key. Verify GEMINI_API_KEY in .env.",
                    status_code=401,
                )
            if code == 404 or "not_found" in lower_msg:
                return GeminiAPIError(
                    code="MODEL_NOT_FOUND",
                    message=f"Configured Gemini model '{self.model_name}' is unavailable. Update GEMINI_MODEL in .env.",
                    status_code=400,
                )
            if code == 429 or "resource_exhausted" in lower_msg or "quota" in lower_msg:
                if "per day" in lower_msg or "requestsperday" in lower_msg:
                    return GeminiAPIError(
                        code="DAILY_QUOTA_EXCEEDED",
                        message="Daily Gemini API free-tier request quota exceeded. Please retry after quota resets or switch keys.",
                        status_code=429,
                    )
                return GeminiAPIError(
                    code="RATE_LIMIT_EXCEEDED",
                    message="Gemini API rate limit or quota exceeded. Please wait a moment and retry.",
                    status_code=429,
                )
            if code >= 500:
                return GeminiAPIError(
                    code="PROVIDER_UNAVAILABLE",
                    message="Gemini API is temporarily unavailable. Please retry shortly.",
                    status_code=503,
                )
            return GeminiAPIError(
                code="GEMINI_API_ERROR",
                message=f"Gemini API error ({code}): Request could not be completed.",
                status_code=502,
            )

        if "timeout" in lower_msg or "timed out" in lower_msg:
            return GeminiAPIError(
                code="GEMINI_TIMEOUT",
                message=f"Gemini request timed out after {self.timeout_seconds}s. Please retry.",
                status_code=504,
            )

        return GeminiAPIError(
            code="GEMINI_CONNECTION_ERROR",
            message="Could not connect to Gemini API. Check internet connectivity and retry.",
            status_code=502,
        )

    def _is_retryable(self, err: GeminiAPIError) -> bool:
        """Determines whether an API failure is transient and safe to retry."""
        return err.code in {
            "RATE_LIMIT_EXCEEDED",
            "PROVIDER_UNAVAILABLE",
            "GEMINI_TIMEOUT",
            "GEMINI_CONNECTION_ERROR",
        }

    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 3000,
        response_mime_type: Optional[str] = None,
    ) -> str:
        """
        Generates text from the configured Gemini model with exponential backoff retries.
        Raises GeminiAPIError on missing key, invalid key, quota exhaustion, or network error.
        """
        client = self._get_client()
        gen_config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type=response_mime_type,
        )

        last_error: Optional[GeminiAPIError] = None
        for attempt in range(self.max_retries):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=gen_config,
                )
                text = (response.text or "").strip()
                if not text:
                    raise GeminiAPIError(
                        code="EMPTY_RESPONSE",
                        message="Gemini returned an empty response. Please retry.",
                        status_code=502,
                    )
                return text
            except GeminiAPIError as ge:
                last_error = ge
                if not self._is_retryable(ge) or attempt == self.max_retries - 1:
                    raise ge
            except Exception as exc:
                mapped = self._map_api_error(exc)
                last_error = mapped
                if not self._is_retryable(mapped) or attempt == self.max_retries - 1:
                    raise mapped

            # Wait longer on 429 RPM rate limits vs brief network blips
            wait_s = 12 * (attempt + 1) if (last_error and last_error.code == "RATE_LIMIT_EXCEEDED") else (2**attempt)
            time.sleep(wait_s)

        if last_error:
            raise last_error
        raise GeminiAPIError("UNKNOWN_ERROR", "Gemini generation failed unexpectedly.")

    @staticmethod
    def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
        """Strips optional markdown code fences and parses a JSON object."""
        cleaned = raw_text.strip()
        fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL | re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        # Fallback slice between outermost braces if extra commentary slipped in
        if not cleaned.startswith("{"):
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                cleaned = cleaned[start : end + 1]

        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("Expected top-level JSON object.")
        return parsed

    def generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.15,
        max_output_tokens: int = 4096,
    ) -> Dict[str, Any]:
        """
        Requests a structured JSON object from Gemini and validates it.
        If initial JSON parsing fails, performs one automatic correction retry
        before raising GeminiAPIError('INVALID_JSON', ...).
        """
        raw = self.generate_text(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
        )
        try:
            return self._extract_json_payload(raw)
        except Exception as first_err:
            # One correction retry as required by specification
            repair_prompt = (
                "The previous response was not valid JSON.\n"
                f"Parse error: {first_err}\n\n"
                "Return ONLY a single valid JSON object matching the exact schema requested. "
                "Do not include markdown code fences or explanatory prose.\n\n"
                f"Malformed output to fix:\n{raw[:3500]}"
            )
            repaired = self.generate_text(
                prompt=repair_prompt,
                system_instruction="You fix malformed JSON into strict valid JSON without altering facts.",
                temperature=0.0,
                max_output_tokens=max_output_tokens,
                response_mime_type="application/json",
            )
            try:
                return self._extract_json_payload(repaired)
            except Exception as second_err:
                raise GeminiAPIError(
                    code="INVALID_JSON",
                    message=f"Gemini returned malformed structured output after retry: {second_err}",
                    status_code=502,
                )


# Singleton instance used across backend modules
ai_engine = GeminiEngine()
