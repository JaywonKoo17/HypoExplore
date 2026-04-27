"""Gemini-based implementation of the generative AI service interface."""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from google import genai
from google.genai import types

from .genai_service import TextGenerationService
from .openai_service import (
    _build_hypothesis_text_format,
    _build_text_format,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default retry settings
# ---------------------------------------------------------------------------
APP_LEVEL_MAX_RETRIES = 3
APP_LEVEL_RETRY_DELAY = 5.0


def _strip_additional_properties(obj: Any) -> Any:
    """Recursively remove 'additionalProperties' keys from a JSON schema.

    The Gemini SDK rejects schemas containing ``additionalProperties``, which
    the OpenAI schema builders include.  We strip them here so we can reuse the
    same schema definitions.
    """
    if isinstance(obj, dict):
        return {
            k: _strip_additional_properties(v)
            for k, v in obj.items()
            if k != "additionalProperties"
        }
    if isinstance(obj, list):
        return [_strip_additional_properties(item) for item in obj]
    return obj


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


def _cap_schema_depth(node: dict, max_depth: int = 5, current_depth: int = 0) -> dict:
    """Cap JSON schema nesting so Gemini's depth limit is not exceeded.

    Objects and arrays each count as one nesting level.  When a non-primitive
    node would push past *max_depth*, it is collapsed to ``{"type": "string"}``
    so the model emits a serialised form that we can parse back afterwards.
    """
    node_type = node.get("type")

    if node_type in ("string", "number", "integer", "boolean", "null"):
        return node

    if current_depth >= max_depth:
        return {"type": "string"}

    if node_type == "object":
        new_props = {
            k: _cap_schema_depth(v, max_depth, current_depth + 1)
            for k, v in node.get("properties", {}).items()
        }
        result = {k: v for k, v in node.items() if k != "properties"}
        result["properties"] = new_props
        return result

    if node_type == "array":
        items = node.get("items", {})
        new_items = _cap_schema_depth(items, max_depth, current_depth + 1)
        result = {k: v for k, v in node.items() if k != "items"}
        result["items"] = new_items
        return result

    return node


def _restore_flattened_arrays(ideas: list) -> list:
    """Convert fields that were flattened to strings back into lists.

    When ``_cap_schema_depth`` collapses ``tags`` or ``connected_hypotheses``
    inside ``new_hypotheses`` to plain strings, the model may emit them as
    JSON arrays-in-a-string or comma-separated values.  This function
    normalises them back to proper Python lists.
    """
    _ARRAY_FIELDS = ("tags", "connected_hypotheses")

    for idea in ideas:
        hyps = idea.get("new_hypotheses")
        if not isinstance(hyps, list):
            continue
        for hyp in hyps:
            if not isinstance(hyp, dict):
                continue
            for field in _ARRAY_FIELDS:
                val = hyp.get(field)
                if not isinstance(val, str):
                    continue
                # Try JSON first (e.g. '["a","b"]')
                try:
                    parsed = json.loads(val)
                    if isinstance(parsed, list):
                        hyp[field] = [str(x) for x in parsed]
                        continue
                except (json.JSONDecodeError, ValueError):
                    pass
                # Fallback: comma-separated
                hyp[field] = [s.strip() for s in val.split(",") if s.strip()]
    return ideas


class GeminiService(TextGenerationService):
    """Gemini implementation of the text generation service.

    Uses the ``google-genai`` SDK (``google.genai.Client``) and reads API
    keys from ``GOOGLE_API_KEY``, ``GOOGLE_API_KEY1``–``GOOGLE_API_KEY20``
    environment variables.  On transient errors the service rotates to the
    next available key before retrying.
    """

    _API_KEY_ENV_VARS = [
        "GOOGLE_API_KEY", "GOOGLE_API_KEY1", "GOOGLE_API_KEY2", "GOOGLE_API_KEY3",
        "GOOGLE_API_KEY4", "GOOGLE_API_KEY5", "GOOGLE_API_KEY6",
        "GOOGLE_API_KEY7", "GOOGLE_API_KEY8", "GOOGLE_API_KEY9", "GOOGLE_API_KEY10",
        "GOOGLE_API_KEY11", "GOOGLE_API_KEY12", "GOOGLE_API_KEY13",
        "GOOGLE_API_KEY14", "GOOGLE_API_KEY15", "GOOGLE_API_KEY16", "GOOGLE_API_KEY17",
        "GOOGLE_API_KEY18", "GOOGLE_API_KEY19", "GOOGLE_API_KEY20",
    ]

    def __init__(self, client: genai.Client | None = None) -> None:
        import os

        if client is not None:
            self._clients: List[genai.Client] = [client]
            self._current_client_idx = 0
            self._client = client
        else:
            # Explicitly load test.env and .env from repo root so all keys are available
            _repo_root = Path(__file__).resolve().parent.parent
            try:
                from dotenv import load_dotenv
                for env_file in ("test.env", ".env"):
                    env_path = _repo_root / env_file
                    if env_path.exists():
                        load_dotenv(dotenv_path=env_path, override=False)
            except ImportError:
                pass

            self._clients = []
            self._current_client_idx = 0
            seen_keys: set = set()
            for var in self._API_KEY_ENV_VARS:
                key = os.environ.get(var)
                if key and key not in seen_keys:
                    seen_keys.add(key)
                    try:
                        self._clients.append(genai.Client(api_key=key))
                        logger.debug("GeminiService: client initialized from %s", var)
                    except Exception as exc:
                        logger.warning("Failed to create Gemini client from %s: %s", var, exc)
            if not self._clients:
                raise ValueError(
                    "No GOOGLE_API_KEY* environment variables are set. "
                    "Set at least GOOGLE_API_KEY1 via .env / test.env before "
                    "creating GeminiService."
                )
            self._client = self._clients[0]
            n = len(self._clients)
            logger.info("GeminiService: %d API key(s) loaded for rotation", n)
            print(f"GeminiService: {n} API key(s) loaded for rotation", flush=True)

    # ------------------------------------------------------------------
    # Key rotation helper
    # ------------------------------------------------------------------
    def _rotate_client(self) -> None:
        """Round-robin to the next available API-key client."""
        if len(self._clients) <= 1:
            return
        self._current_client_idx = (self._current_client_idx + 1) % len(self._clients)
        self._client = self._clients[self._current_client_idx]
        logger.info(
            "GeminiService: rotated to API key %d/%d",
            self._current_client_idx + 1,
            len(self._clients),
        )

    # ------------------------------------------------------------------
    # Retry helper
    # ------------------------------------------------------------------
    def _call_with_retry(
        self,
        fn,
        *,
        max_retries: int = APP_LEVEL_MAX_RETRIES,
        base_delay: float = APP_LEVEL_RETRY_DELAY,
        label: str = "API call",
    ):
        """Call *fn* with application-level retry on transient errors.

        On transient errors (429, quota, rate limit, etc.) the service rotates
        to the next API key before retrying.  Because *fn* captures
        ``self._client`` via closure, updating ``self._client`` in
        ``_rotate_client`` makes the next invocation of *fn* use the new key.

        Total retry budget: ``max_retries * len(self._clients)`` so each key
        is attempted up to *max_retries* times.
        """
        total_attempts = max_retries * len(self._clients)
        last_exc: Exception | None = None
        for attempt in range(1, total_attempts + 1):
            try:
                return fn()
            except Exception as exc:
                exc_name = type(exc).__name__
                is_transient = any(
                    kw in exc_name.lower()
                    for kw in ("timeout", "connection", "unavailable", "resource", "deadline")
                ) or any(
                    kw in str(exc).lower()
                    for kw in ("429", "500", "503", "quota", "rate", "timeout")
                )
                if not is_transient:
                    raise
                last_exc = exc
                if attempt < total_attempts:
                    self._rotate_client()
                    delay = base_delay * (2 ** ((attempt - 1) // len(self._clients)))
                    logger.warning(
                        "[%s] %s on attempt %d/%d – rotating key & retrying in %.1fs: %s",
                        label, exc_name, attempt, total_attempts, delay, exc,
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        "[%s] %s on attempt %d/%d – giving up: %s",
                        label, exc_name, attempt, total_attempts, exc,
                    )
        raise last_exc  # type: ignore[misc]

    # ------------------------------------------------------------------
    # brainstorm_research_ideas
    # ------------------------------------------------------------------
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
        # Build JSON schema (same builders as OpenAI service)
        if use_hypothesis_schema:
            text_format = _build_hypothesis_text_format(
                include_reasoning=is_evolution_mode,
                include_related_papers=include_related_papers,
            )
        else:
            text_format = _build_text_format()

        # Extract the inner schema and clean it for Gemini
        inner_schema = _strip_additional_properties(text_format["schema"])
        inner_schema = _cap_schema_depth(inner_schema)

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_json_schema=inner_schema,
        )
        if temperature is not None:
            config.temperature = temperature
        if max_output_tokens is not None:
            config.max_output_tokens = max_output_tokens

        parse_retries = 3
        last_exc: Exception | None = None
        for parse_attempt in range(1, parse_retries + 1):
            response = self._call_with_retry(
                lambda: self._client.models.generate_content(
                    model=model,
                    contents=user_prompt,
                    config=config,
                ),
                label="brainstorm_research_ideas",
            )

            raw_text = response.text
            try:
                payload = self._parse_json_response(raw_text)
                ideas = self._normalize_ideas_payload(payload, raw_text)
                return _restore_flattened_arrays(ideas)
            except RuntimeError as exc:
                last_exc = exc
                if parse_attempt < parse_retries:
                    logger.warning(
                        "[brainstorm_research_ideas] JSON parse failed on attempt %d/%d "
                        "– retrying API call: %s",
                        parse_attempt, parse_retries, exc,
                    )
                    time.sleep(APP_LEVEL_RETRY_DELAY)
                else:
                    logger.error(
                        "[brainstorm_research_ideas] JSON parse failed on all %d attempts.",
                        parse_retries,
                    )
        raise last_exc  # type: ignore[misc]

    # ------------------------------------------------------------------
    # generate_text
    # ------------------------------------------------------------------
    def generate_text(
        self,
        user_prompt: str,
        system_prompt: str,
        model: str,
        temperature: Optional[float],
        max_output_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
        )
        if temperature is not None:
            config.temperature = temperature
        if max_output_tokens is not None:
            config.max_output_tokens = max_output_tokens

        response = self._call_with_retry(
            lambda: self._client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=config,
            ),
            label="generate_text",
        )

        return response.text

    # ------------------------------------------------------------------
    # generate_text_with_images
    # ------------------------------------------------------------------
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
        # Build content parts: images first, then text
        parts: List[types.Part] = []

        for image_path in images:
            path = Path(image_path)
            if path.exists():
                media_type = _get_image_media_type(path)
                image_bytes = path.read_bytes()
                parts.append(
                    types.Part.from_bytes(data=image_bytes, mime_type=media_type)
                )

        parts.append(types.Part.from_text(text=user_prompt))

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
        )
        if temperature is not None:
            config.temperature = temperature
        if max_output_tokens is not None:
            config.max_output_tokens = max_output_tokens

        response = self._call_with_retry(
            lambda: self._client.models.generate_content(
                model=model,
                contents=parts,
                config=config,
            ),
            label="generate_text_with_images",
        )

        return response.text

    # ------------------------------------------------------------------
    # JSON parsing helpers (reused from OpenAI service logic)
    # ------------------------------------------------------------------
    @staticmethod
    def _repair_truncated_json(text: str) -> str:
        """Best-effort repair of JSON truncated mid-generation.

        Handles unterminated strings, trailing commas, and missing closing
        brackets / braces.  Not bullet-proof, but covers the most common
        Gemini truncation patterns.
        """
        # 1. Close an unterminated string literal.
        #    Count unescaped quotes; if odd, the last string was cut off.
        quote_positions = [m.start() for m in re.finditer(r'(?<!\\)"', text)]
        if len(quote_positions) % 2 == 1:
            text += '"'

        # 2. Strip any trailing comma (invalid after last value)
        text = re.sub(r",\s*$", "", text)

        # 3. Close unmatched brackets / braces
        open_b, close_b = 0, 0
        open_sq, close_sq = 0, 0
        in_string = False
        prev_char = ""
        for ch in text:
            if ch == '"' and prev_char != "\\":
                in_string = not in_string
            if not in_string:
                if ch == "{":
                    open_b += 1
                elif ch == "}":
                    close_b += 1
                elif ch == "[":
                    open_sq += 1
                elif ch == "]":
                    close_sq += 1
            prev_char = ch

        text += "]" * (open_sq - close_sq)
        text += "}" * (open_b - close_b)

        return text

    @staticmethod
    def _parse_json_response(raw_text: str) -> Any:
        """Parse the raw text into JSON, with repair fallback for truncation."""
        # Fast path: valid JSON as-is
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            pass

        # Try extracting the first JSON object/array substring
        start = raw_text.find("{")
        start_arr = raw_text.find("[")
        if start_arr != -1 and (start == -1 or start_arr < start):
            start = start_arr
        if start != -1:
            snippet = raw_text[start:]
            # Try as-is first (maybe there's trailing garbage)
            end = max(snippet.rfind("}"), snippet.rfind("]"))
            if end != -1:
                try:
                    return json.loads(snippet[: end + 1])
                except json.JSONDecodeError:
                    pass
            # Try repairing the truncated snippet
            try:
                repaired = GeminiService._repair_truncated_json(snippet)
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

        # Nothing worked
        raise RuntimeError(
            "Model response could not be parsed as JSON. "
            "Try lowering the temperature or inspecting the raw output.\n"
            f"Raw (first 500 chars): {raw_text[:500]}"
        )

    @staticmethod
    def _normalize_ideas_payload(payload: Any, raw_text: str) -> List[Dict[str, Any]]:
        """Normalize different payload shapes into a list of idea dicts."""
        if isinstance(payload, dict):
            ideas = payload.get("ideas")
            if isinstance(ideas, list):
                sanitized = [idea for idea in ideas if isinstance(idea, dict)]
                if sanitized:
                    return sanitized
            if GeminiService._looks_like_idea(payload):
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
        """Heuristic check to determine if a dict looks like an idea."""
        common_keys = {"title", "novelty", "target_improvement", "architecture_spec"}
        if not common_keys.issubset(candidate.keys()):
            return False
        standard_keys = {"summary", "hypothesis"}
        hypothesis_keys = {"description", "intuition"}
        has_standard = standard_keys.issubset(candidate.keys())
        has_hypothesis = hypothesis_keys.issubset(candidate.keys())
        if not (has_standard or has_hypothesis):
            return False
        arch_spec = candidate.get("architecture_spec")
        if not isinstance(arch_spec, dict):
            return False
        required_arch_keys = {
            "core_ideas", "core_blocks", "network_structure",
            "tunable_aspects", "invariants",
        }
        return required_arch_keys.issubset(arch_spec.keys())
