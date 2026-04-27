"""OpenAI-based implementation of the generative AI service interface."""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import httpx
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

from .genai_service import TextGenerationService

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default timeout / retry settings
# ---------------------------------------------------------------------------
DEFAULT_TIMEOUT = httpx.Timeout(
    600.0,       # read/write/pool timeout (seconds) – reasoning models can take a while
    connect=10.0  # connection timeout
)
DEFAULT_MAX_RETRIES = 2        # SDK-level retries (429, 5xx)
APP_LEVEL_MAX_RETRIES = 3      # our own retry for timeouts / connection errors
APP_LEVEL_RETRY_DELAY = 5.0    # base delay (seconds) between retries

# Reasoning model prefixes — these don't support temperature/top_p
_REASONING_MODEL_PREFIXES = ("o1", "o3", "gpt-5", "gpt-5.")


def _is_reasoning_model(model: str) -> bool:
    """Return True if *model* is a reasoning model that rejects temperature."""
    m = model.lower().strip()
    return any(m.startswith(p) for p in _REASONING_MODEL_PREFIXES)


def _encode_image_to_base64(image_path: Union[str, Path]) -> str:
    """Read an image file and encode it to base64."""
    path = Path(image_path)
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def _get_image_media_type(image_path: Union[str, Path]) -> str:
    """Determine the media type of an image based on its extension."""
    path = Path(image_path)
    extension = path.suffix.lower()
    media_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    return media_types.get(extension, "image/png")


def _build_text_format() -> Dict[str, Any]:
    """Build JSON schema for standard (non-hypothesis) brainstorming mode."""
    return {
        "type": "json_schema",
        "name": "research_ideas",
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "ideas": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "title": {"type": "string"},
                            "summary": {"type": "string"},
                            "hypothesis": {"type": "string"},
                            "novelty": {"type": "string"},
                            "target_improvement": {"type": "string"},
                            "impact": {"type": "string"},
                            "next_steps": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "evolution_rationale": {"type": "string"},
                            "architecture_spec": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "representation": {"type": "string"},
                                    "core_ideas": {"type": "string"},
                                    "core_blocks": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                    "network_structure": {"type": "string"},
                                    "tunable_aspects": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                    "invariants": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                },
                                "required": [
                                    "representation",
                                    "core_ideas",
                                    "core_blocks",
                                    "network_structure",
                                    "tunable_aspects",
                                    "invariants",
                                ],
                            },
                        },
                        "required": [
                            "title",
                            "summary",
                            "hypothesis",
                            "novelty",
                            "target_improvement",
                            "impact",
                            "next_steps",
                            "evolution_rationale",
                            "architecture_spec",
                        ],
                    },
                }
            },
            "required": ["ideas"],
        },
    }


def _build_hypothesis_text_format(
    include_reasoning: bool = False,
    include_related_papers: bool = False
) -> Dict[str, Any]:
    """Build JSON schema for hypothesis-aware brainstorming mode.

    This schema matches the output format expected by hypothesis-aware prompts:
    - Uses 'description' and 'intuition' instead of 'summary' and 'hypothesis'
    - Includes 'existing_hypotheses' and 'new_hypotheses' arrays
    - No 'representation' field in architecture_spec

    Args:
        include_reasoning: If True, include 'reasoning' object (for evolution mode).
                          If False, omit it (for root mode).
        include_related_papers: If True, include 'related_papers' array (for web search mode).
    """
    # Base properties for hypothesis schema
    item_properties = {
        "title": {"type": "string"},
        "description": {"type": "string"},
        "intuition": {"type": "string"},
        "novelty": {"type": "string"},
        "target_improvement": {"type": "string"},
        "existing_hypotheses": {
            "type": "array",
            "items": {"type": "string"},
        },
        "new_hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "text": {"type": "string"},
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "initial_confidence": {"type": "number"},
                    "reasoning": {"type": "string"},
                    "connected_hypotheses": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "text",
                    "tags",
                    "initial_confidence",
                    "reasoning",
                    "connected_hypotheses",
                ],
            },
        },
        "architecture_spec": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "core_ideas": {"type": "string"},
                "core_blocks": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "network_structure": {"type": "string"},
                "tunable_aspects": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "invariants": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": [
                "core_ideas",
                "core_blocks",
                "network_structure",
                "tunable_aspects",
                "invariants",
            ],
        },
    }

    # Base required fields
    required_fields = [
        "title",
        "description",
        "intuition",
        "novelty",
        "target_improvement",
        "existing_hypotheses",
        "new_hypotheses",
        "architecture_spec",
    ]

    # Add reasoning for evolution mode
    if include_reasoning:
        item_properties["reasoning"] = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "parent_analysis": {"type": "string"},
                "failure_analysis": {"type": "string"},
                "hypothesis_usage": {"type": "string"},
                "proposed_changes": {"type": "string"},
            },
            "required": [
                "parent_analysis",
                "failure_analysis",
                "hypothesis_usage",
                "proposed_changes",
            ],
        }
        required_fields.append("reasoning")

    # Add related_papers for web search mode
    if include_related_papers:
        item_properties["related_papers"] = {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "title": {"type": "string"},
                    "year": {"type": "integer"},
                    "url": {"type": "string"},
                    "key_idea": {"type": "string"},
                    "why_relevant": {"type": "string"},
                    "difference_from_proposal": {"type": "string"},
                },
                "required": [
                    "title",
                    "year",
                    "url",
                    "key_idea",
                    "why_relevant",
                    "difference_from_proposal",
                ],
            },
        }
        required_fields.append("related_papers")

    return {
        "type": "json_schema",
        "name": "research_ideas",
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "ideas": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": item_properties,
                        "required": required_fields,
                    },
                }
            },
            "required": ["ideas"],
        },
    }


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_output_text(response: Any) -> str:
    direct = getattr(response, "output_text", None)
    if direct:
        return direct

    chunks: List[str] = []
    output_items: Iterable[Any] = _get(response, "output", [])
    if isinstance(output_items, dict):
        output_items = output_items.values()

    for item in output_items:
        content = _get(item, "content", [])
        if not content:
            continue
        if isinstance(content, dict):
            content = content.values()
        for block in content:
            block_type = _get(block, "type")
            if block_type in {"output_text", "text"}:
                text = _get(block, "text", "")
                if text:
                    chunks.append(text)

    if not chunks:
        raise RuntimeError("No textual content returned from the Responses API.")
    return "".join(chunks)


def _extract_parsed_json(response: Any) -> Any:
    """
    Try to extract already-parsed JSON from a Responses API object.

    When using the JSON schema/text format, the SDK typically exposes a
    `parsed` field on the content blocks. If we can find that, we should use
    it directly instead of re-parsing the raw text, which can be brittle.
    """
    output_items: Iterable[Any] = _get(response, "output", [])
    if isinstance(output_items, dict):
        output_items = output_items.values()

    for item in output_items:
        content = _get(item, "content", [])
        if not content:
            continue
        if isinstance(content, dict):
            content = content.values()
        for block in content:
            parsed = _get(block, "parsed", None)
            if parsed is not None:
                return parsed
    return None


def _build_messages(system_prompt: str, user_prompt: str) -> List[Dict[str, Any]]:
    return [
        {
            "type": "message",
            "role": "system",
            "content": [{"type": "input_text", "text": system_prompt}],
        },
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": user_prompt}],
        },
    ]


def _openai_api_key_primary() -> str | None:
    """Return primary OpenAI API key from environment."""
    return os.getenv("OPENAI_API_KEY") or None


def _openai_api_key_fallback() -> str | None:
    """Return fallback OpenAI API key (OPENAI_API_KEY1) from environment."""
    return os.getenv("OPENAI_API_KEY1") or None


def _make_openai_client(api_key: str | None = None) -> OpenAI:
    """Create an OpenAI client with the given key or default from env."""
    key = api_key or _openai_api_key_primary()
    return OpenAI(
        api_key=key,
        timeout=DEFAULT_TIMEOUT,
        max_retries=DEFAULT_MAX_RETRIES,
    )


class OpenAIService(TextGenerationService):
    def __init__(self, client: OpenAI | None = None) -> None:
        if client is not None:
            self._client = client
            self._using_fallback_key = False
        else:
            self._client = _make_openai_client()
            self._using_fallback_key = False

    # ------------------------------------------------------------------
    # Retry helper
    # ------------------------------------------------------------------
    def _call_with_retry(
        self,
        fn,
        *,
        max_retries: int = APP_LEVEL_MAX_RETRIES,
        base_delay: float = APP_LEVEL_RETRY_DELAY,
        timeout_override: httpx.Timeout | None = None,
        label: str = "API call",
    ):
        """Call *fn* with application-level retry on timeout / connection errors.

        If the primary API key fails (e.g. auth or rate limit), retries once
        using OPENAI_API_KEY1 when set. ``fn`` is a zero-argument callable
        that performs the actual API request (and must use self._client).
        Retries use exponential back-off: *base_delay* * 2^attempt.
        """
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                return fn()
            except (APITimeoutError, APIConnectionError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt < max_retries:
                    delay = base_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "[%s] %s on attempt %d/%d – retrying in %.1fs: %s",
                        label, type(exc).__name__, attempt, max_retries, delay, exc,
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        "[%s] %s on attempt %d/%d – giving up: %s",
                        label, type(exc).__name__, attempt, max_retries, exc,
                    )
            except (AuthenticationError, RateLimitError) as exc:
                last_exc = exc
                break  # do not retry same key; try fallback below
            except Exception as exc:
                last_exc = exc
                break

        # Forward to fallback key (OPENAI_API_KEY1) if available and not already using it
        fallback_key = _openai_api_key_fallback()
        if (
            fallback_key
            and not self._using_fallback_key
            and last_exc is not None
        ):
            logger.warning(
                "[%s] Primary key failed (%s). Retrying with OPENAI_API_KEY1: %s",
                label, type(last_exc).__name__, last_exc,
            )
            self._client = _make_openai_client(api_key=fallback_key)
            self._using_fallback_key = True
            try:
                return fn()
            except Exception as retry_exc:
                logger.error(
                    "[%s] Fallback key also failed: %s", label, retry_exc,
                )
                raise retry_exc from last_exc

        if last_exc is not None:
            raise last_exc  # type: ignore[misc]
        raise RuntimeError(f"[{label}] No result and no exception")  # should not happen

    def brainstorm_research_ideas(
        self,
        user_prompt: str,
        system_prompt: str,
        model: str,
        temperature: Optional[float],
        max_output_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        use_hypothesis_schema: bool = False,
        is_evolution_mode: bool = False,
        include_related_papers: bool = False,
    ) -> List[Dict[str, Any]]:
        """Generate research ideas using structured JSON output.

        Args:
            user_prompt: User instruction for idea generation
            system_prompt: System context and instructions
            model: Model identifier to use
            temperature: Sampling temperature (None = use default).
                Silently ignored for reasoning models (o1, o3, gpt-5*).
            max_output_tokens: Max output tokens (thinking + visible output).
                Essential for reasoning models that consume tokens on CoT.
            reasoning_effort: Reasoning effort for thinking models
                ("low", "medium", "high", or "none"). Ignored for
                non-reasoning models.
            use_hypothesis_schema: If True, use hypothesis-aware schema with
                'description', 'intuition', 'new_hypotheses' fields. If False,
                use standard schema with 'summary', 'hypothesis' fields.
            is_evolution_mode: If True and use_hypothesis_schema is True, include
                'reasoning' object in the schema (for evolution prompts).
            include_related_papers: If True and use_hypothesis_schema is True,
                include 'related_papers' array in schema (for curated papers mode).

        Returns:
            List of idea dictionaries
        """
        # Choose schema based on mode
        if use_hypothesis_schema:
            text_format = _build_hypothesis_text_format(
                include_reasoning=is_evolution_mode,
                include_related_papers=include_related_papers,
            )
        else:
            text_format = _build_text_format()

        create_kwargs: Dict[str, Any] = {
            "model": model,
            "input": _build_messages(system_prompt, user_prompt),
            "text": {"format": text_format},
        }
        is_reasoning = _is_reasoning_model(model)
        if temperature is not None and not is_reasoning:
            create_kwargs["temperature"] = temperature
        if max_output_tokens is not None:
            create_kwargs["max_output_tokens"] = max_output_tokens
        if reasoning_effort is not None and is_reasoning:
            create_kwargs["reasoning"] = {"effort": reasoning_effort}

        # -----------------------------------------------------------
        # Retry loop: handles output truncation and JSON parse failures.
        # Reasoning models can exhaust their token budget,
        # producing truncated JSON.  We detect this and retry with a
        # higher max_output_tokens, and also retry on parse failures.
        # -----------------------------------------------------------
        _JSON_PARSE_MAX_RETRIES = 2
        _MAX_OUTPUT_TOKENS_CAP = 100_000

        for json_attempt in range(1, _JSON_PARSE_MAX_RETRIES + 1):
            response = self._call_with_retry(
                lambda: self._client.responses.create(**create_kwargs),
                label="brainstorm_research_ideas",
            )

            # -- Detect output truncation (Responses API status field) --
            resp_status = getattr(response, "status", None)
            if resp_status == "incomplete":
                incomplete = getattr(response, "incomplete_details", None)
                reason = (
                    getattr(incomplete, "reason", "unknown")
                    if incomplete
                    else "unknown"
                )
                current_max = create_kwargs.get("max_output_tokens") or 32_768
                new_max = min(current_max * 2, _MAX_OUTPUT_TOKENS_CAP)
                logger.warning(
                    "[brainstorm] Response truncated (reason: %s, "
                    "max_output_tokens: %d). Retrying with %d.",
                    reason, current_max, new_max,
                )
                create_kwargs["max_output_tokens"] = new_max
                # Immediately retry with the higher budget
                response = self._call_with_retry(
                    lambda: self._client.responses.create(**create_kwargs),
                    label="brainstorm_research_ideas_retry",
                )

            # -- Extract and parse JSON --
            raw_text = _extract_output_text(response)
            parsed_payload = _extract_parsed_json(response)
            if parsed_payload is not None:
                payload = parsed_payload
                break

            try:
                payload = self._parse_json_response(raw_text)
                break
            except RuntimeError:
                if json_attempt < _JSON_PARSE_MAX_RETRIES:
                    logger.warning(
                        "[brainstorm] JSON parse failed (attempt %d/%d, "
                        "raw length=%d chars). Retrying API call...",
                        json_attempt, _JSON_PARSE_MAX_RETRIES, len(raw_text),
                    )
                    continue
                raise

        ideas = self._normalize_ideas_payload(payload, raw_text)
        return ideas

    def generate_text(
        self,
        user_prompt: str,
        system_prompt: str,
        model: str,
        temperature: Optional[float],
        max_output_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ) -> str:
        """Generate text completion from the supplied prompts.
        
        Args:
            user_prompt: User instruction or query
            system_prompt: System context and instructions
            model: Model identifier to use
            temperature: Sampling temperature (None = use default).
                Silently ignored for reasoning models.
            max_output_tokens: Max output tokens (thinking + visible output).
            reasoning_effort: Reasoning effort for thinking models.
            
        Returns:
            Generated text string
        """
        create_kwargs: Dict[str, Any] = {
            "model": model,
            "input": _build_messages(system_prompt, user_prompt),
        }
        is_reasoning = _is_reasoning_model(model)
        if temperature is not None and not is_reasoning:
            create_kwargs["temperature"] = temperature
        if max_output_tokens is not None:
            create_kwargs["max_output_tokens"] = max_output_tokens
        if reasoning_effort is not None and is_reasoning:
            create_kwargs["reasoning"] = {"effort": reasoning_effort}

        response = self._call_with_retry(
            lambda: self._client.responses.create(**create_kwargs),
            label="generate_text",
        )

        # Extract text from response
        raw_text = _extract_output_text(response)
        return raw_text

    def generate_text_with_images(
        self,
        user_prompt: str,
        system_prompt: str,
        images: List[Union[str, Path]],
        model: str,
        temperature: Optional[float],
        max_output_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ) -> str:
        """Generate text completion from prompts and images (VLM).
        
        Args:
            user_prompt: User instruction or query
            system_prompt: System context and instructions
            images: List of image file paths to include in the prompt
            model: VLM model identifier to use (e.g., gpt-5-mini)
            temperature: Sampling temperature (None = use default).
                Silently ignored for reasoning models.
            max_output_tokens: Max output tokens (thinking + visible output).
            reasoning_effort: Reasoning effort for thinking models.
            
        Returns:
            Generated text string
        """
        # Build content array with images and text
        content: List[Dict[str, Any]] = []
        
        # Add images first
        for image_path in images:
            path = Path(image_path)
            if path.exists():
                base64_data = _encode_image_to_base64(path)
                media_type = _get_image_media_type(path)
                content.append({
                    "type": "input_image",
                    "image_url": f"data:{media_type};base64,{base64_data}",
                })
        
        # Add text prompt
        content.append({
            "type": "input_text",
            "text": user_prompt,
        })
        
        # Build messages with VLM-compatible format
        messages = [
            {
                "type": "message",
                "role": "system",
                "content": [{"type": "input_text", "text": system_prompt}],
            },
            {
                "type": "message",
                "role": "user",
                "content": content,
            },
        ]
        
        create_kwargs: Dict[str, Any] = {
            "model": model,
            "input": messages,
        }
        is_reasoning = _is_reasoning_model(model)
        if temperature is not None and not is_reasoning:
            create_kwargs["temperature"] = temperature
        if max_output_tokens is not None:
            create_kwargs["max_output_tokens"] = max_output_tokens
        if reasoning_effort is not None and is_reasoning:
            create_kwargs["reasoning"] = {"effort": reasoning_effort}

        response = self._call_with_retry(
            lambda: self._client.responses.create(**create_kwargs),
            label="generate_text_with_images",
        )

        # Extract text from response
        raw_text = _extract_output_text(response)
        return raw_text

    @staticmethod
    def _repair_truncated_json(text: str) -> str:
        """Attempt to repair truncated JSON by closing open delimiters.

        Scans *text* tracking open braces, brackets, and strings.  When the
        text ends mid-structure (e.g. because the model hit its output-token
        limit), the method truncates back to the last successfully closed
        value and appends the necessary closing ``]`` / ``}`` delimiters.

        Returns the repaired string.  Raises ``ValueError`` if the text does
        not look like repairable JSON.
        """
        if not text or text[0] not in "{[":
            raise ValueError("Text does not start with '{' or '['")

        # -- scan to find the last position that is "safe" to truncate at --
        stack: list[str] = []          # tracks open { and [
        in_string = False
        escape_next = False
        last_safe = -1                 # index of last char that ended a value

        for i, ch in enumerate(text):
            if escape_next:
                escape_next = False
                continue

            if in_string:
                if ch == "\\":
                    escape_next = True
                elif ch == '"':
                    in_string = False
                    last_safe = i
                continue

            # outside a string
            if ch == '"':
                in_string = True
            elif ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]":
                if stack and stack[-1] == ch:
                    stack.pop()
                    last_safe = i
                else:
                    # mismatched close – treat as end of parseable region
                    break
            elif ch in ",: \t\n\r":
                pass
            else:
                # part of a literal (true/false/null/number)
                last_safe = i

        # If the string ended inside a quoted value, truncate to just
        # before the opening quote of that unterminated string.
        if in_string:
            # Walk backwards to find the opening quote
            quote_start = text.rfind('"', 0, len(text))
            if quote_start > 0:
                last_safe = quote_start - 1

        if last_safe < 0:
            raise ValueError("Could not find a safe truncation point")

        truncated = text[: last_safe + 1].rstrip()

        # Remove any trailing comma (invalid before a closing delimiter)
        while truncated and truncated[-1] == ",":
            truncated = truncated[:-1].rstrip()

        # Strip a trailing colon + optional key (truncated mid key-value pair)
        if truncated and truncated[-1] == ":":
            # Remove `: "key"` – back up to the comma or opening brace
            truncated = truncated[:-1].rstrip()
            if truncated and truncated[-1] == '"':
                # Remove the orphaned key string
                q = truncated.rfind('"', 0, len(truncated) - 1)
                if q >= 0:
                    truncated = truncated[:q].rstrip()
                    # Remove trailing comma left behind
                    if truncated and truncated[-1] == ",":
                        truncated = truncated[:-1].rstrip()

        # Re-scan to figure out what is still open after truncation
        stack2: list[str] = []
        in_str2 = False
        esc2 = False
        for ch in truncated:
            if esc2:
                esc2 = False
                continue
            if in_str2:
                if ch == "\\":
                    esc2 = True
                elif ch == '"':
                    in_str2 = False
                continue
            if ch == '"':
                in_str2 = True
            elif ch in "{[":
                stack2.append("}" if ch == "{" else "]")
            elif ch in "}]":
                if stack2 and stack2[-1] == ch:
                    stack2.pop()

        # Append closing delimiters in reverse order
        repaired = truncated + "".join(reversed(stack2))
        return repaired

    @staticmethod
    def _parse_json_response(raw_text: str) -> Any:
        """Parse the raw text into JSON, with multi-stage repair for truncated output.

        Stages:
          1. ``json.loads(raw_text)`` – fast path for well-formed JSON.
          2. Extract the first ``{…}`` or ``[…]`` substring and try again.
          3. Run ``_repair_truncated_json`` on the extracted substring to close
             open delimiters (handles output truncation from reasoning models).
        """
        # Stage 1 – direct parse
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            pass

        # Stage 2 – extract outermost JSON substring
        start = raw_text.find("{")
        start_arr = raw_text.find("[")
        if start == -1 or (start_arr != -1 and start_arr < start):
            start = start_arr
        end = max(raw_text.rfind("}"), raw_text.rfind("]"))

        if start != -1 and end != -1 and end > start:
            snippet = raw_text[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                pass
        else:
            # No closing delimiter found – the entire tail is truncated.
            # Use everything from the opening delimiter onward.
            snippet = raw_text[start:] if start != -1 else None

        # Stage 3 – attempt incremental repair of truncated JSON
        if snippet:
            try:
                repaired = OpenAIService._repair_truncated_json(snippet)
                result = json.loads(repaired)
                logger.info(
                    "[_parse_json_response] Repaired truncated JSON "
                    "(%d chars raw -> %d chars repaired)",
                    len(raw_text), len(repaired),
                )
                return result
            except (json.JSONDecodeError, ValueError):
                pass

        preview = raw_text[:500]
        raise RuntimeError(
            "Model response could not be parsed as JSON even after repair. "
            f"Raw length={len(raw_text)} chars. Preview:\n{preview}"
        )

    @staticmethod
    def _normalize_ideas_payload(payload: Any, raw_text: str) -> List[Dict[str, Any]]:
        """Normalize different payload shapes into a list of idea dictionaries."""
        if isinstance(payload, dict):
            ideas = payload.get("ideas")
            if isinstance(ideas, list):
                sanitized = [idea for idea in ideas if isinstance(idea, dict)]
                if sanitized:
                    return sanitized
            # Handle single-idea responses without the {"ideas": [...]} wrapper.
            if OpenAIService._looks_like_idea(payload):
                return [payload]
        elif isinstance(payload, list):
            sanitized = [idea for idea in payload if isinstance(idea, dict)]
            if sanitized:
                return sanitized

        raise RuntimeError(
            "No ideas returned by the model. Raw response:\n"
            f"{raw_text.strip()[:2000]}"
        )

    @staticmethod
    def _looks_like_idea(candidate: Dict[str, Any]) -> bool:
        """Heuristic check to determine if a dict looks like an idea.

        Supports both standard mode and hypothesis-aware mode outputs.
        """
        # Common required keys for both modes
        common_keys = {"title", "novelty", "target_improvement", "architecture_spec"}
        if not common_keys.issubset(candidate.keys()):
            return False

        # Check for standard mode keys OR hypothesis-aware mode keys
        standard_keys = {"summary", "hypothesis"}
        hypothesis_keys = {"description", "intuition"}

        has_standard = standard_keys.issubset(candidate.keys())
        has_hypothesis = hypothesis_keys.issubset(candidate.keys())

        if not (has_standard or has_hypothesis):
            return False

        # Check that architecture_spec has the required nested fields
        arch_spec = candidate.get("architecture_spec")
        if not isinstance(arch_spec, dict):
            return False

        # Required arch keys (representation optional in hypothesis-aware mode)
        required_arch_keys = {
            "core_ideas",
            "core_blocks",
            "network_structure",
            "tunable_aspects",
            "invariants",
        }
        return required_arch_keys.issubset(arch_spec.keys())