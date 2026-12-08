"""
ResearchX Centralized LLM Provider Manager
(Groq Primary -> Gemini 4 Hydrogen Secondary -> Google Gemini Fallback).

Implements one unified LLM orchestration layer for all ResearchX features:
1. Primary Provider: Groq API (`groq` Python SDK, default `openai/gpt-oss-120b`).
2. Secondary Provider: Google Gemini 4 Hydrogen (`gemini-4-hydrogen`) via the official
   `google-genai` Interactions API (`client.interactions.create`), with configurable
   `thinking_level` (`low`, `medium`, `high`, `xhigh`; defaults to `high`), native JSON
   `response_format`, optional `previous_interaction_id`, and strict compliance with
   Hydrogen rules (no `temperature`/`top_p`/`top_k`, no explicit cache fields, no `minimal`).
3. Final Fallback Provider: Google Gemini (`google-genai` SDK, default `gemini-3.5-flash-lite`).
4. Structured failure classification:
   - Never wastes retries on permanent errors (missing/invalid API key, 401/403 auth, 404 model,
     invalid thinking level) or exhausted daily quotas (HTTP 429 daily limits).
   - Performs bounded retries only on transient network, timeout, 5xx, or short RPM limits.
   - Falls back cleanly along `provider_order` (`groq -> gemini_hydrogen -> gemini`) on failure,
     empty output, or invalid JSON after repair retry.
5. Thread-safe observability telemetry tracking requested/used provider, model name,
   thinking level / interaction ID (when applicable), latency (ms), retry count, fallback status,
   success/failure, and error category without exposing API keys.
"""

import json
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from groq import Groq

from app import config


class GeminiAPIError(Exception):
    """Structured error raised when configured LLM providers cannot fulfill a request."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 502,
        provider: str = "llm",
        attempts: Optional[List[Dict[str, Any]]] = None,
    ):
        """
        Initializes a normalized provider exception.

        Args:
            code: Machine-readable error code (e.g., RATE_LIMIT_EXCEEDED).
            message: Redacted human-readable diagnostic message.
            status_code: Suggested HTTP status code for API propagation.
            provider: Originating provider identifier or 'all'.
            attempts: Ordered per-provider failure tracebacks/metadata.
        """
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.provider = provider
        self.attempts = attempts or []


# Clean alias emphasizing centralized multi-provider architecture
LLMProviderError = GeminiAPIError


PERMANENT_OR_QUOTA_ERROR_CODES = {
    "MISSING_API_KEY",
    "INVALID_API_KEY",
    "AUTH_ERROR",
    "MODEL_NOT_FOUND",
    "DAILY_QUOTA_EXCEEDED",
    "INVALID_THINKING_LEVEL",
}

TRANSIENT_ERROR_CODES = {
    "RATE_LIMIT_EXCEEDED",
    "PROVIDER_UNAVAILABLE",
    "TIMEOUT",
    "GEMINI_TIMEOUT",
    "CONNECTION_ERROR",
    "GEMINI_CONNECTION_ERROR",
    "EMPTY_RESPONSE",
}


class LLMProviderManager:
    """Centralized Groq-first, Gemini-fallback LLM manager with full observability."""

    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        groq_model: Optional[str] = None,
        gemini_hydrogen_api_key: Optional[str] = None,
        gemini_hydrogen_model: Optional[str] = None,
        hydrogen_thinking_level: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        gemini_model: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        max_retries: Optional[int] = None,
        provider_order: Optional[List[str]] = None,
    ):
        """
        Initializes provider credentials, failover priority, and thread-safe telemetry.

        Args:
            groq_api_key: Explicit Groq API key override (defaults to config).
            groq_model: Explicit Groq model ID override.
            gemini_hydrogen_api_key: Explicit Gemini 4 Hydrogen API key override.
            gemini_hydrogen_model: Explicit Gemini 4 Hydrogen model ID override.
            hydrogen_thinking_level: Default Hydrogen thinking depth (`low`, `medium`, `high`, `xhigh`).
            gemini_api_key: Explicit Gemini fallback key override.
            gemini_model: Explicit Gemini fallback model ID override.
            timeout_seconds: Per-request network timeout in seconds.
            max_retries: Maximum transient retry attempts per provider.
            provider_order: Failover sequence (defaults to `config.LLM_PROVIDER_ORDER`:
                `['groq', 'gemini_hydrogen', 'gemini']`).
        """
        self.groq_api_key = (groq_api_key if groq_api_key is not None else config.GROQ_API_KEY).strip()
        self.groq_model = (groq_model or config.GROQ_MODEL).strip()
        self.hydrogen_api_key = (
            gemini_hydrogen_api_key if gemini_hydrogen_api_key is not None else config.GEMINI_HYDROGEN_API_KEY
        ).strip()
        self.hydrogen_model = (gemini_hydrogen_model or config.GEMINI_HYDROGEN_MODEL).strip() or "gemini-4-hydrogen"
        self.hydrogen_thinking_level = (
            hydrogen_thinking_level or config.GEMINI_HYDROGEN_THINKING_LEVEL
        ).strip().lower() or "high"
        self.gemini_api_key = (gemini_api_key if gemini_api_key is not None else config.GEMINI_API_KEY).strip()
        self.gemini_model = (gemini_model or config.GEMINI_MODEL).strip()

        raw_order = provider_order if provider_order is not None else list(config.LLM_PROVIDER_ORDER)
        self.provider_order = [p.strip().lower() for p in raw_order if p and p.strip()] or [
            "groq",
            "gemini_hydrogen",
            "gemini",
        ]

        # Backward compatibility attributes
        self.api_key = self.gemini_api_key
        if self._is_key_set(self.groq_api_key, "YOUR_GROQ"):
            self.model_name = self.groq_model
        elif self._is_key_set(self.hydrogen_api_key, "YOUR_GEMINI_HYDROGEN"):
            self.model_name = self.hydrogen_model
        else:
            self.model_name = self.gemini_model

        self.timeout_seconds = timeout_seconds or config.GEMINI_TIMEOUT_SECONDS
        self.max_retries = max_retries or config.GEMINI_MAX_RETRIES

        self._groq_client: Optional[Groq] = None
        self._hydrogen_client: Optional[genai.Client] = None
        self._gemini_client: Optional[genai.Client] = None
        self._lock = threading.Lock()
        self._tls = threading.local()
        self._stats: Dict[str, Any] = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "groq_successes": 0,
            "hydrogen_successes": 0,
            "hydrogen_fallbacks": 0,
            "gemini_fallbacks": 0,
            "gemini_direct_successes": 0,
            "total_retries": 0,
            "latencies_ms": [],
            "error_counts": {},
            "recent_events": [],
        }

    @staticmethod
    def _is_key_set(key_val: str, placeholder_token: str) -> bool:
        """Returns True when an API key is non-empty and not an unedited template placeholder."""
        val = (key_val or "").strip()
        if not val:
            return False
        up = val.upper()
        if placeholder_token in up or "YOUR_NEW_" in up or up.startswith("YOUR_"):
            return False
        return True

    def is_groq_configured(self) -> bool:
        """Returns True when both GROQ_API_KEY and GROQ_MODEL are populated."""
        return self._is_key_set(self.groq_api_key, "YOUR_GROQ") and bool(self.groq_model)

    def is_hydrogen_configured(self) -> bool:
        """Returns True when both GEMINI_HYDROGEN_API_KEY and GEMINI_HYDROGEN_MODEL are populated."""
        return self._is_key_set(self.hydrogen_api_key, "YOUR_GEMINI_HYDROGEN") and bool(self.hydrogen_model)

    def is_gemini_configured(self) -> bool:
        """Returns True when both GEMINI_API_KEY and GEMINI_MODEL are populated."""
        return self._is_key_set(self.gemini_api_key, "YOUR_GEMINI") and bool(self.gemini_model)

    def _model_for(self, provider: str) -> str:
        """Maps a canonical provider key (`groq`, `gemini_hydrogen`, `gemini`) to its model ID."""
        if provider == "groq":
            return self.groq_model
        if provider == "gemini_hydrogen":
            return self.hydrogen_model
        return self.gemini_model

    def is_configured(self) -> bool:
        """Returns True if at least one LLM provider in `provider_order` has a configured API key."""
        checks = {
            "groq": self.is_groq_configured,
            "gemini_hydrogen": self.is_hydrogen_configured,
            "gemini": self.is_gemini_configured,
        }
        return any(checks[p]() for p in self.provider_order if p in checks)

    def _redact_secrets(self, text: str) -> str:
        """Scrubs configured API keys from exception strings before logging or HTTP return."""
        out = str(text or "")
        for secret in (self.groq_api_key, self.hydrogen_api_key, self.gemini_api_key, self.api_key):
            if secret and len(secret) > 6 and secret in out:
                out = out.replace(secret, "[REDACTED]")
        return out

    def _get_groq_client(self) -> Groq:
        """Lazily instantiates a Groq SDK client with internal SDK retries disabled."""
        if not self.is_groq_configured():
            raise LLMProviderError(
                code="MISSING_API_KEY",
                message="GROQ_API_KEY is not configured in .env.",
                status_code=401,
                provider="groq",
            )
        if self._groq_client is None:
            self._groq_client = Groq(
                api_key=self.groq_api_key,
                timeout=float(self.timeout_seconds),
                max_retries=0,
            )
        return self._groq_client

    def _get_hydrogen_client(self) -> genai.Client:
        """Lazily instantiates a `google-genai` client configured for Gemini 4 Hydrogen Interactions."""
        if not self.is_hydrogen_configured():
            raise LLMProviderError(
                code="MISSING_API_KEY",
                message="GEMINI_HYDROGEN_API_KEY is not configured in .env.",
                status_code=401,
                provider="gemini_hydrogen",
            )
        if self._hydrogen_client is None:
            self._hydrogen_client = genai.Client(
                api_key=self.hydrogen_api_key,
                http_options=types.HttpOptions(
                    timeout=self.timeout_seconds * 1000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._hydrogen_client

    def _get_gemini_client(self) -> genai.Client:
        """Lazily instantiates a google-genai client with millisecond request timeout."""
        if not self.is_gemini_configured():
            raise LLMProviderError(
                code="MISSING_API_KEY",
                message="GEMINI_API_KEY is missing or placeholder in .env.",
                status_code=401,
                provider="gemini",
            )
        if self._gemini_client is None:
            self._gemini_client = genai.Client(
                api_key=self.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=self.timeout_seconds * 1000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._gemini_client

    def validate_startup(self, check_remote: bool = True) -> Dict[str, Any]:
        """
        Safely checks Groq (primary), Gemini 4 Hydrogen (secondary), and legacy Gemini (fallback)
        readiness without exposing secrets or fabricating connections when keys are absent.
        """
        groq_ok = self.is_groq_configured()
        hydrogen_ok = self.is_hydrogen_configured()
        gemini_ok = self.is_gemini_configured()

        try:
            hydrogen_level = config.validate_hydrogen_thinking_level(self.hydrogen_thinking_level)
        except ValueError:
            hydrogen_level = self.hydrogen_thinking_level

        status_summary: Dict[str, Any] = {
            "primary_provider": self.provider_order[0] if self.provider_order else "groq",
            "secondary_provider": self.provider_order[1] if len(self.provider_order) > 1 else None,
            "fallback_provider": self.provider_order[2] if len(self.provider_order) > 2 else None,
            "provider_order": list(self.provider_order),
            "providers": {
                "groq": {
                    "configured": groq_ok,
                    "model": self.groq_model,
                    "status": "READY" if groq_ok else "MISSING_API_KEY",
                },
                "gemini_hydrogen": {
                    "configured": hydrogen_ok,
                    "model": self.hydrogen_model,
                    "api": "Interactions API",
                    "thinking_level": hydrogen_level,
                    "status": "KEY_PRESENT" if hydrogen_ok else "NOT_CONFIGURED",
                },
                "gemini": {
                    "configured": gemini_ok,
                    "model": self.gemini_model,
                    "status": "KEY_PRESENT" if gemini_ok else "MISSING_API_KEY",
                },
            },
        }

        if check_remote and hydrogen_ok:
            try:
                h_client = self._get_hydrogen_client()
                info = h_client.models.get(model=self.hydrogen_model)
                status_summary["providers"]["gemini_hydrogen"]["status"] = "READY"
                status_summary["providers"]["gemini_hydrogen"]["model"] = getattr(
                    info, "name", self.hydrogen_model
                )
            except Exception as exc:
                mapped = self._map_provider_error("gemini_hydrogen", exc)
                status_summary["providers"]["gemini_hydrogen"]["status"] = mapped.code
                status_summary["providers"]["gemini_hydrogen"]["message"] = mapped.message

        if check_remote and gemini_ok:
            try:
                client = self._get_gemini_client()
                info = client.models.get(model=self.gemini_model)
                status_summary["providers"]["gemini"]["status"] = "READY"
                status_summary["providers"]["gemini"]["model"] = getattr(info, "name", self.gemini_model)
            except Exception as exc:
                mapped = self._map_provider_error("gemini", exc)
                status_summary["providers"]["gemini"]["status"] = mapped.code
                status_summary["providers"]["gemini"]["message"] = mapped.message

        if check_remote and groq_ok:
            try:
                g_client = self._get_groq_client()
                models_resp = g_client.models.list()
                available_ids = {getattr(m, "id", "") for m in (getattr(models_resp, "data", None) or [])}
                if available_ids and self.groq_model not in available_ids:
                    status_summary["providers"]["groq"]["status"] = "MODEL_NOT_FOUND"
                    status_summary["providers"]["groq"]["message"] = (
                        f"Configured Groq model '{self.groq_model}' is unavailable for this key."
                    )
                else:
                    status_summary["providers"]["groq"]["status"] = "READY"
            except Exception as exc:
                mapped = self._map_provider_error("groq", exc)
                status_summary["providers"]["groq"]["status"] = mapped.code
                status_summary["providers"]["groq"]["message"] = mapped.message

        active_ready = any(
            status_summary["providers"][p]["configured"]
            and status_summary["providers"][p]["status"] in {"READY", "KEY_PRESENT"}
            for p in self.provider_order
            if p in status_summary["providers"]
        )
        any_cfg = groq_ok or hydrogen_ok or gemini_ok
        overall_status = (
            "READY" if active_ready else ("DEGRADED" if any_cfg else "MISSING_API_KEY")
        )
        active_provider = next(
            (p for p in self.provider_order if p in status_summary["providers"] and status_summary["providers"][p]["configured"]),
            "none",
        )
        active_model = self._model_for(active_provider) if active_provider != "none" else "none"

        msg_parts = [
            f"{p}={status_summary['providers'][p]['status']}"
            for p in self.provider_order
            if p in status_summary["providers"]
        ]
        status_summary.update({
            "configured": any_cfg,
            "provider": active_provider,
            "model": active_model,
            "model_available": active_ready,
            "status": overall_status,
            "message": "; ".join(msg_parts) + ".",
        })
        return status_summary

    def _map_provider_error(self, provider: str, exc: Exception) -> LLMProviderError:
        """Converts SDK or transport exceptions into safe, classified LLMProviderError objects."""
        if isinstance(exc, LLMProviderError):
            return exc

        raw_msg = self._redact_secrets(str(exc))
        low = raw_msg.lower()
        code_num = getattr(exc, "status_code", None) or getattr(exc, "code", None)

        if isinstance(exc, genai_errors.APIError):
            code_num = getattr(exc, "code", None) or 500

        # Permanent authentication / invalid API key errors (zero retries)
        if code_num in (401, 403) or any(
            k in low for k in ("api key not valid", "invalid api key", "invalid_api_key", "unauthorized", "permission_denied", "authentication")
        ):
            return LLMProviderError(
                code="INVALID_API_KEY",
                message=f"Invalid or unauthorized {provider.upper()} API key.",
                status_code=401,
                provider=provider,
            )

        # Model unavailable (zero retries)
        if code_num == 404 or "not_found" in low or "model_not_found" in low or "does not exist" in low:
            model_ref = self._model_for(provider)
            return LLMProviderError(
                code="MODEL_NOT_FOUND",
                message=f"Configured {provider} model '{model_ref}' is unavailable.",
                status_code=400,
                provider=provider,
            )

        # Payload / context / TPM size overflow (zero retries -> fail over immediately to larger-window fallback)
        if code_num == 413 or any(
            k in low for k in ("request too large", "payload too large", "reduce your message", "context_length_exceeded", "tokens per minute")
        ):
            return LLMProviderError(
                code="PROMPT_TOO_LARGE",
                message=f"{provider.upper()} request exceeded provider token-size limit.",
                status_code=413,
                provider=provider,
            )

        # Rate limit vs exhausted daily quota
        if code_num == 429 or "rate_limit" in low or "rate limit" in low or "resource_exhausted" in low or "quota" in low or "tokens per day" in low or "requests per day" in low:
            if any(k in low for k in ("per day", "requestsperday", "daily", "tokens per day")):
                return LLMProviderError(
                    code="DAILY_QUOTA_EXCEEDED",
                    message=f"{provider.upper()} daily request/token quota exceeded.",
                    status_code=429,
                    provider=provider,
                )
            return LLMProviderError(
                code="RATE_LIMIT_EXCEEDED",
                message=f"{provider.upper()} rate limit exceeded. Retrying or falling back.",
                status_code=429,
                provider=provider,
            )

        if isinstance(code_num, int) and code_num >= 500:
            return LLMProviderError(
                code="PROVIDER_UNAVAILABLE",
                message=f"{provider.upper()} service temporarily unavailable (HTTP {code_num}).",
                status_code=503,
                provider=provider,
            )

        if "timeout" in low or "timed out" in low:
            return LLMProviderError(
                code="GEMINI_TIMEOUT" if provider == "gemini" else "TIMEOUT",
                message=f"{provider.upper()} request timed out after {self.timeout_seconds}s.",
                status_code=504,
                provider=provider,
            )

        if any(k in low for k in ("connect", "network", "dns", "getaddrinfo", "ssl", "eof")):
            return LLMProviderError(
                code="GEMINI_CONNECTION_ERROR" if provider == "gemini" else "CONNECTION_ERROR",
                message=f"Could not connect to {provider.upper()} API.",
                status_code=502,
                provider=provider,
            )

        return LLMProviderError(
            code="PROVIDER_API_ERROR",
            message=f"{provider.upper()} request could not be completed.",
            status_code=502,
            provider=provider,
        )

    def _is_retryable(self, err: LLMProviderError) -> bool:
        """Determines whether an error is transient and worth bounded retry."""
        return err.code in TRANSIENT_ERROR_CODES

    def _call_groq_once(
        self,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        max_output_tokens: int,
        response_mime_type: Optional[str],
    ) -> str:
        """
        Executes a single non-streaming Groq chat completion call.

        Args:
            prompt: User or task prompt content.
            system_instruction: Optional system persona instruction.
            temperature: Sampling temperature.
            max_output_tokens: Requested completion token cap (floored for reasoning models).
            response_mime_type: When 'application/json', enforces JSON object mode.

        Returns:
            Stripped assistant response string.

        Raises:
            LLMProviderError: If Groq returns empty content or raises an SDK exception.
        """
        client = self._get_groq_client()
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        user_content = prompt
        effective_max_tokens = int(max_output_tokens)
        # Reasoning models (e.g., gpt-oss-120b) share max_tokens with hidden chain-of-thought;
        # setting reasoning_effort='low' and enforcing minimum token floors prevents empty JSON outputs.
        if "gpt-oss" in self.groq_model.lower():
            effective_max_tokens = max(effective_max_tokens, 2048 if response_mime_type == "application/json" else 512)
        kwargs: Dict[str, Any] = {
            "model": self.groq_model,
            "messages": messages + [{"role": "user", "content": user_content}],
            "temperature": temperature,
            "max_tokens": effective_max_tokens,
        }
        if "gpt-oss" in self.groq_model.lower():
            kwargs["reasoning_effort"] = "low"
        if response_mime_type == "application/json":
            kwargs["response_format"] = {"type": "json_object"}
            # Groq's json_object mode rejects prompts that do not explicitly mention 'json'
            if "json" not in user_content.lower():
                kwargs["messages"][-1]["content"] = user_content + "\nReturn a single valid JSON object."

        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            err_low = str(exc).lower()
            is_retry_or_quota = any(
                tok in err_low for tok in ("429", "413", "502", "503", "rate_limit", "tokens per minute", "too large")
            )
            alt_models = [
                m for m in ("qwen/qwen3.8-27b", "openai/gpt-oss-20b")
                if m.lower() != self.groq_model.lower()
            ]
            if is_retry_or_quota and alt_models:
                resp = None
                last_alt_exc: Exception = exc
                for alt_m in alt_models:
                    try:
                        fb_kwargs = {k: v for k, v in kwargs.items() if k != "reasoning_effort"}
                        fb_kwargs["model"] = alt_m
                        fb_kwargs["max_tokens"] = min(effective_max_tokens, 3600)
                        if "gpt-oss" in alt_m.lower():
                            fb_kwargs["reasoning_effort"] = "low"
                        resp = client.chat.completions.create(**fb_kwargs)
                        break
                    except Exception as alt_exc:
                        last_alt_exc = alt_exc
                if resp is None:
                    raise last_alt_exc
            else:
                raise
        text = ((resp.choices[0].message.content if resp and resp.choices else "") or "").strip()
        if not text:
            raise LLMProviderError(
                code="EMPTY_RESPONSE",
                message="Groq returned an empty response.",
                status_code=502,
                provider="groq",
            )
        return text

    def _resolve_hydrogen_thinking_level(self, thinking_level: Optional[str]) -> str:
        """Validates requested Hydrogen thinking depth, rejecting unsupported values like 'minimal'."""
        try:
            return config.validate_hydrogen_thinking_level(
                thinking_level or self.hydrogen_thinking_level
            )
        except ValueError as exc:
            raise LLMProviderError(
                code="INVALID_THINKING_LEVEL",
                message=str(exc),
                status_code=400,
                provider="gemini_hydrogen",
            )

    def _call_hydrogen_once(
        self,
        prompt: str,
        system_instruction: Optional[str],
        max_output_tokens: int,
        response_mime_type: Optional[str],
        response_schema: Optional[Any] = None,
        thinking_level: Optional[str] = None,
        previous_interaction_id: Optional[str] = None,
        background: bool = False,
        store: bool = True,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Executes a Gemini 4 Hydrogen request using the official Google GenAI Interactions API.

        Enforces Gemini 4 Hydrogen requirements:
        - Passes `model=self.hydrogen_model` (`gemini-4-hydrogen`) via `client.interactions.create`.
        - Uses `generation_config={'thinking_level': ...}` (`low`, `medium`, `high`, `xhigh`).
        - Omits unsupported sampling fields (`temperature`, `top_p`, `top_k`) and explicit caching fields.
        - Uses `response_format` for JSON structured output and `previous_interaction_id` for state.

        Args:
            prompt: User or task prompt content.
            system_instruction: Optional system persona instruction.
            max_output_tokens: Requested token cap (applied only for background > 65536 decodes).
            response_mime_type: When `'application/json'`, attaches Interactions `response_format`.
            response_schema: Optional JSON Schema object for structured output validation.
            thinking_level: Optional override (`low`, `medium`, `high`, `xhigh`).
            previous_interaction_id: Prior interaction ID for stateful multi-turn sessions.
            background: Whether to invoke asynchronous background execution.
            store: Whether server stores interaction state (required for multi-turn/background).

        Returns:
            Tuple of `(output_text, hydrogen_metadata_dict)`.

        Raises:
            LLMProviderError: On invalid thinking level, failed status, or empty text output.
        """
        client = self._get_hydrogen_client()
        lvl = self._resolve_hydrogen_thinking_level(thinking_level)
        gen_cfg: Dict[str, Any] = {"thinking_level": lvl}
        if background and int(max_output_tokens) > 65536:
            gen_cfg["max_output_tokens"] = int(max_output_tokens)

        kwargs: Dict[str, Any] = {
            "model": self.hydrogen_model,
            "input": prompt,
            "generation_config": gen_cfg,
            "store": bool(store or background or previous_interaction_id),
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if previous_interaction_id:
            kwargs["previous_interaction_id"] = previous_interaction_id
        if background:
            kwargs["background"] = True
        if response_mime_type == "application/json":
            fmt: Dict[str, Any] = {"type": "text", "mime_type": "application/json"}
            if response_schema:
                fmt["schema"] = response_schema
            kwargs["response_format"] = fmt

        interaction = client.interactions.create(**kwargs)
        if background and getattr(interaction, "status", None) in ("in_progress", "queued"):
            deadline = time.perf_counter() + float(self.timeout_seconds)
            while (
                getattr(interaction, "status", None) in ("in_progress", "queued")
                and time.perf_counter() < deadline
            ):
                time.sleep(2.0)
                interaction = client.interactions.get(id=interaction.id)

        if getattr(interaction, "status", None) == "failed":
            err_msg = self._redact_secrets(str(getattr(interaction, "error", "Interaction failed.")))
            raise LLMProviderError(
                code="PROVIDER_API_ERROR",
                message=f"Gemini 4 Hydrogen interaction failed: {err_msg}",
                status_code=502,
                provider="gemini_hydrogen",
            )

        text = (getattr(interaction, "output_text", None) or "").strip()
        if not text:
            # Extract text parts directly across model_output steps if convenience helper is None
            parts: List[str] = []
            for step in getattr(interaction, "steps", None) or []:
                if getattr(step, "type", None) == "model_output":
                    for item in getattr(step, "content", None) or []:
                        if getattr(item, "type", None) == "text" and getattr(item, "text", None):
                            parts.append(item.text)
            text = "".join(parts).strip()

        if not text:
            raise LLMProviderError(
                code="EMPTY_RESPONSE",
                message="Gemini 4 Hydrogen returned an empty response.",
                status_code=502,
                provider="gemini_hydrogen",
            )
        meta = {
            "interaction_id": getattr(interaction, "id", None),
            "thinking_level": lvl,
            "usage": str(getattr(interaction, "usage", "") or "") or None,
        }
        return text, meta

    def _call_gemini_once(
        self,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        max_output_tokens: int,
        response_mime_type: Optional[str],
    ) -> str:
        """
        Executes a single Google Gemini `generate_content` call.

        Args:
            prompt: User or task prompt content.
            system_instruction: Optional system persona instruction.
            temperature: Sampling temperature.
            max_output_tokens: Maximum output tokens allowed.
            response_mime_type: Optional structured MIME output constraint.

        Returns:
            Stripped Gemini text response.

        Raises:
            LLMProviderError: When Gemini returns empty content.
        """
        client = self._get_gemini_client()
        gen_config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type=response_mime_type,
        )
        response = client.models.generate_content(
            model=self.gemini_model,
            contents=prompt,
            config=gen_config,
        )
        text = (response.text or "").strip()
        if not text:
            raise LLMProviderError(
                code="EMPTY_RESPONSE",
                message="Gemini returned an empty response.",
                status_code=502,
                provider="gemini",
            )
        return text

    def _invoke_provider_with_retries(
        self,
        provider: str,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        max_output_tokens: int,
        response_mime_type: Optional[str],
        thinking_level: Optional[str] = None,
        response_schema: Optional[Any] = None,
        previous_interaction_id: Optional[str] = None,
    ) -> Tuple[str, int, str, Dict[str, Any]]:
        """Executes single provider (`groq`, `gemini_hydrogen`, or `gemini`) with bounded retries on transient failures."""
        retries_used = 0
        model_name = self._model_for(provider)
        last_err: Optional[LLMProviderError] = None

        for attempt in range(max(1, self.max_retries)):
            extra_meta: Dict[str, Any] = {}
            try:
                if provider == "groq":
                    txt = self._call_groq_once(prompt, system_instruction, temperature, max_output_tokens, response_mime_type)
                elif provider == "gemini_hydrogen":
                    txt, extra_meta = self._call_hydrogen_once(
                        prompt=prompt,
                        system_instruction=system_instruction,
                        max_output_tokens=max_output_tokens,
                        response_mime_type=response_mime_type,
                        response_schema=response_schema,
                        thinking_level=thinking_level,
                        previous_interaction_id=previous_interaction_id,
                    )
                else:
                    txt = self._call_gemini_once(prompt, system_instruction, temperature, max_output_tokens, response_mime_type)
                if not (txt or "").strip():
                    raise LLMProviderError(
                        code="EMPTY_RESPONSE",
                        message=f"{provider.upper()} returned an empty response.",
                        status_code=502,
                        provider=provider,
                    )
                return txt, retries_used, model_name, extra_meta
            except Exception as exc:
                mapped = self._map_provider_error(provider, exc)
                last_err = mapped
                if not self._is_retryable(mapped) or attempt >= max(1, self.max_retries) - 1:
                    raise mapped
                retries_used += 1
                time.sleep(min(4.0, 1.5 * (attempt + 1)))

        if last_err:
            raise last_err
        raise LLMProviderError("PROVIDER_API_ERROR", f"{provider} failed unexpectedly.", provider=provider)

    def _record_telemetry(self, telemetry: Dict[str, Any]) -> None:
        """Records thread-local call metadata and aggregates global provider statistics."""
        self._tls.last_telemetry = telemetry
        with self._lock:
            st = self._stats
            st["total_requests"] += 1
            st["total_retries"] += telemetry.get("retry_count", 0)
            st["latencies_ms"].append(telemetry.get("generation_latency_ms", 0.0))
            if len(st["latencies_ms"]) > 500:
                st["latencies_ms"] = st["latencies_ms"][-500:]

            if telemetry.get("success"):
                st["successful_requests"] += 1
                used = telemetry.get("provider_used")
                if used == "groq":
                    st["groq_successes"] += 1
                elif used == "gemini_hydrogen":
                    if telemetry.get("fallback_used"):
                        st["hydrogen_fallbacks"] += 1
                    st["hydrogen_successes"] += 1
                else:
                    if telemetry.get("fallback_used"):
                        st["gemini_fallbacks"] += 1
                    else:
                        st["gemini_direct_successes"] += 1
            else:
                st["failed_requests"] += 1
                err_cat = telemetry.get("error_category") or "UNKNOWN_ERROR"
                st["error_counts"][err_cat] = st["error_counts"].get(err_cat, 0) + 1

            st["recent_events"].append({
                "timestamp": round(time.time(), 2),
                "provider_requested": telemetry.get("provider_requested"),
                "provider_used": telemetry.get("provider_used"),
                "model_name": telemetry.get("model_name"),
                "thinking_level": telemetry.get("thinking_level"),
                "generation_latency_ms": telemetry.get("generation_latency_ms"),
                "fallback_used": telemetry.get("fallback_used"),
                "fallback_reason": telemetry.get("fallback_reason"),
                "retry_count": telemetry.get("retry_count"),
                "success": telemetry.get("success"),
                "error_category": telemetry.get("error_category"),
            })
            if len(st["recent_events"]) > 50:
                st["recent_events"] = st["recent_events"][-50:]

    def get_last_telemetry(self) -> Dict[str, Any]:
        """Returns safe observability telemetry for the most recent LLM call on this thread."""
        return dict(getattr(self._tls, "last_telemetry", None) or {})

    def get_observability_stats(self) -> Dict[str, Any]:
        """Returns aggregate safe provider metrics (no secrets)."""
        with self._lock:
            st = self._stats
            total = st["total_requests"]
            lats = st["latencies_ms"]
            total_fallbacks = st["hydrogen_fallbacks"] + st["gemini_fallbacks"]
            return {
                "provider_priority": list(self.provider_order),
                "groq_model": self.groq_model,
                "gemini_hydrogen_model": self.hydrogen_model,
                "gemini_hydrogen_thinking_level": self.hydrogen_thinking_level,
                "gemini_model": self.gemini_model,
                "total_requests": total,
                "successful_requests": st["successful_requests"],
                "failed_requests": st["failed_requests"],
                "groq_successes": st["groq_successes"],
                "hydrogen_successes": st["hydrogen_successes"],
                "hydrogen_fallbacks": st["hydrogen_fallbacks"],
                "gemini_fallbacks": st["gemini_fallbacks"],
                "gemini_direct_successes": st["gemini_direct_successes"],
                "fallback_rate_pct": round(100.0 * total_fallbacks / total, 1) if total else 0.0,
                "success_rate_pct": round(100.0 * st["successful_requests"] / total, 1) if total else 0.0,
                "total_retries": st["total_retries"],
                "avg_latency_ms": round(sum(lats) / len(lats), 1) if lats else 0.0,
                "error_counts": dict(st["error_counts"]),
                "recent_events": list(st["recent_events"][-10:]),
            }

    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 3000,
        response_mime_type: Optional[str] = None,
        thinking_level: Optional[str] = None,
        response_schema: Optional[Any] = None,
        previous_interaction_id: Optional[str] = None,
    ) -> str:
        """
        Generates text along configured `provider_order` (`groq -> gemini_hydrogen -> gemini`).
        """
        t0 = time.perf_counter()
        requested = self.provider_order[0] if self.provider_order else "groq"
        attempts: List[Dict[str, Any]] = []
        total_retries = 0
        fallback_reason: Optional[str] = None
        last_err: Optional[LLMProviderError] = None

        for idx, provider in enumerate(self.provider_order):
            try:
                txt, r_cnt, m_name, extra = self._invoke_provider_with_retries(
                    provider=provider,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    response_mime_type=response_mime_type,
                    thinking_level=thinking_level,
                    response_schema=response_schema,
                    previous_interaction_id=previous_interaction_id,
                )
                total_retries += r_cnt
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                attempts.append({"provider": provider, "model": m_name, "success": True, "retries": r_cnt})
                self._record_telemetry({
                    "provider_requested": requested,
                    "provider_used": provider,
                    "model_name": m_name,
                    "thinking_level": extra.get("thinking_level"),
                    "interaction_id": extra.get("interaction_id"),
                    "generation_latency_ms": lat_ms,
                    "fallback_used": idx > 0,
                    "fallback_reason": fallback_reason,
                    "retry_count": total_retries,
                    "success": True,
                    "error_category": None,
                    "attempts": attempts,
                })
                return txt
            except LLMProviderError as pe:
                last_err = pe
                if fallback_reason is None and idx == 0:
                    fallback_reason = pe.code
                attempts.append({
                    "provider": provider,
                    "model": self._model_for(provider),
                    "success": False,
                    "error_category": pe.code,
                })

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        err_cat = last_err.code if last_err else "ALL_PROVIDERS_FAILED"
        self._record_telemetry({
            "provider_requested": requested,
            "provider_used": None,
            "model_name": None,
            "generation_latency_ms": lat_ms,
            "fallback_used": len(self.provider_order) > 1,
            "fallback_reason": fallback_reason,
            "retry_count": total_retries,
            "success": False,
            "error_category": err_cat,
            "attempts": attempts,
        })
        if len(self.provider_order) == 1 and last_err:
            raise last_err
        detail = last_err.message if last_err else "All configured providers failed."
        raise LLMProviderError(
            code=err_cat,
            message=f"Generation is temporarily unavailable across configured AI providers. ({detail})",
            status_code=last_err.status_code if last_err else 503,
            provider="all",
            attempts=attempts,
        )

    @staticmethod
    def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
        """Strips optional markdown code fences and parses a single JSON object."""
        cleaned = (raw_text or "").strip()
        fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL | re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()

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
        thinking_level: Optional[str] = None,
        response_schema: Optional[Any] = None,
        previous_interaction_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Requests a structured JSON object along configured `provider_order`
        (`groq -> gemini_hydrogen -> gemini`). If a provider returns invalid JSON,
        performs one repair call before failing over to the next configured provider.
        """
        t0 = time.perf_counter()
        requested = self.provider_order[0] if self.provider_order else "groq"
        attempts: List[Dict[str, Any]] = []
        total_retries = 0
        fallback_reason: Optional[str] = None
        last_err: Optional[LLMProviderError] = None

        for idx, provider in enumerate(self.provider_order):
            model_name = self._model_for(provider)
            try:
                raw, r_cnt, m_name, extra = self._invoke_provider_with_retries(
                    provider=provider,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    response_mime_type="application/json",
                    thinking_level=thinking_level,
                    response_schema=response_schema,
                    previous_interaction_id=previous_interaction_id,
                )
                total_retries += r_cnt
                try:
                    parsed = self._extract_json_payload(raw)
                except Exception as parse_err:
                    total_retries += 1
                    repair_prompt = (
                        "The previous response was not valid JSON.\n"
                        f"Parse error: {parse_err}\n\n"
                        "Return ONLY a single valid JSON object matching the exact schema requested. "
                        "Do not include markdown code fences or explanatory prose.\n\n"
                        f"Malformed output to fix:\n{raw[:16000]}"
                    )
                    repaired, r_cnt2, _, _ = self._invoke_provider_with_retries(
                        provider=provider,
                        prompt=repair_prompt,
                        system_instruction="You fix malformed JSON into strict valid JSON without altering facts.",
                        temperature=0.0,
                        max_output_tokens=max_output_tokens,
                        response_mime_type="application/json",
                        thinking_level=thinking_level,
                        response_schema=response_schema,
                    )
                    total_retries += r_cnt2
                    try:
                        parsed = self._extract_json_payload(repaired)
                    except Exception as second_err:
                        raise LLMProviderError(
                            code="INVALID_JSON",
                            message=f"{provider.upper()} returned invalid JSON after correction retry ({second_err}).",
                            status_code=502,
                            provider=provider,
                        )

                lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                attempts.append({"provider": provider, "model": m_name, "success": True, "retries": r_cnt})
                self._record_telemetry({
                    "provider_requested": requested,
                    "provider_used": provider,
                    "model_name": m_name,
                    "thinking_level": extra.get("thinking_level"),
                    "interaction_id": extra.get("interaction_id"),
                    "generation_latency_ms": lat_ms,
                    "fallback_used": idx > 0,
                    "fallback_reason": fallback_reason,
                    "retry_count": total_retries,
                    "success": True,
                    "error_category": None,
                    "attempts": attempts,
                })
                return parsed
            except LLMProviderError as pe:
                last_err = pe
                if fallback_reason is None and idx == 0:
                    fallback_reason = pe.code
                attempts.append({
                    "provider": provider,
                    "model": model_name,
                    "success": False,
                    "error_category": pe.code,
                })

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        err_cat = last_err.code if last_err else "ALL_PROVIDERS_FAILED"
        self._record_telemetry({
            "provider_requested": requested,
            "provider_used": None,
            "model_name": None,
            "generation_latency_ms": lat_ms,
            "fallback_used": len(self.provider_order) > 1,
            "fallback_reason": fallback_reason,
            "retry_count": total_retries,
            "success": False,
            "error_category": err_cat,
            "attempts": attempts,
        })
        if len(self.provider_order) == 1 and last_err:
            raise last_err
        detail = last_err.message if last_err else "All configured providers failed."
        raise LLMProviderError(
            code=err_cat,
            message=f"Generation is temporarily unavailable across configured AI providers. ({detail})",
            status_code=last_err.status_code if last_err else 503,
            provider="all",
            attempts=attempts,
        )


class GeminiEngine(LLMProviderManager):
    """Backward-compatible single-provider Gemini wrapper."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        max_retries: Optional[int] = None,
    ):
        """Initializes a Gemini-only manager preserving legacy single-provider interfaces."""
        super().__init__(
            groq_api_key="",
            gemini_api_key=api_key,
            gemini_model=model_name,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            provider_order=["gemini"],
        )
        self.api_key = self.gemini_api_key
        self.model_name = self.gemini_model


ai_engine = LLMProviderManager()
