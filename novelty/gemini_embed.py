"""Text embedder used by the Redundancy Filtering Agent.

Wraps Google's gemini-embedding-001 API. Builds a single text from an
architecture's description + a code summary, then returns a normalized
embedding vector. Multiple GOOGLE_API_KEY* values are rotated round-robin
across requests for quota distribution.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Code summarization helpers
# ---------------------------------------------------------------------------

def _extract_forward_methods(code: str) -> str:
    """Extract forward() method bodies from the code as a single string."""
    pattern = r"def forward\(self[^)]*\).*?(?=\n    def |\nclass |\Z)"
    matches = re.findall(pattern, code, re.DOTALL)
    return "\n\n".join(m.strip() for m in matches if m.strip())


def _extract_class_summary(code: str, max_chars: int = 3000) -> str:
    """Extract class declarations and forward methods as a compact summary."""
    parts: List[str] = []

    class_pattern = r"class\s+(\w+)[^:]*:"
    for match in re.finditer(class_pattern, code):
        parts.append(f"class {match.group(1)}")

    forwards = _extract_forward_methods(code)
    if forwards:
        parts.append(forwards)

    result = "\n".join(parts)
    return result[:max_chars] if len(result) > max_chars else result


# ---------------------------------------------------------------------------
# Gemini embedder
# ---------------------------------------------------------------------------

class GeminiEmbedder:
    """Description + code -> Gemini text embedding (rotating API keys).

    Stage 1 of the redundancy filter: embeds an architecture into a fixed-
    dimensional vector that is later used for top-k cosine retrieval.
    """

    _API_KEY_ENV_VARS = [
        "GOOGLE_API_KEY",
        *[f"GOOGLE_API_KEY{i}" for i in range(1, 21)],
    ]

    def __init__(
        self,
        output_dimensionality: int = 256,
        code_extraction: str = "class_summary",
        max_code_chars: int = 4000,
        max_retries: int = 5,
        retry_backoff: float = 2.0,
    ) -> None:
        self.output_dimensionality = output_dimensionality
        self.code_extraction = code_extraction
        self.max_code_chars = max_code_chars
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff

        self._clients: List[Any] = []
        self._clients_initialized = False
        self._current_client_idx = 0
        self._cache: Dict[str, np.ndarray] = {}

    def _init_clients(self) -> None:
        if self._clients_initialized:
            return
        self._clients_initialized = True

        try:
            from dotenv import load_dotenv
            repo_root = Path(__file__).resolve().parent.parent
            for env_file in ("test.env", ".env"):
                env_path = repo_root / env_file
                if env_path.exists():
                    load_dotenv(dotenv_path=env_path, override=False)
        except ImportError:
            pass

        try:
            from google import genai
        except ImportError:
            logger.warning("google-genai not installed; Gemini embedding unavailable")
            return

        seen: set = set()
        for var in self._API_KEY_ENV_VARS:
            key = os.getenv(var)
            if key and key not in seen:
                seen.add(key)
                try:
                    self._clients.append(genai.Client(api_key=key))
                    logger.debug("Gemini embedder: client from %s", var)
                except Exception as e:
                    logger.warning("Failed to create Gemini client from %s: %s", var, e)

        if self._clients:
            n = len(self._clients)
            logger.info("Gemini embedding: %d API key(s) loaded for rotation", n)
            print(f"Gemini embedding: {n} API key(s) loaded for rotation", flush=True)
        else:
            logger.warning("No GOOGLE_API_KEY* set; Gemini embedder will return None")

    def _build_text(self, architecture: Dict[str, Any]) -> str:
        description = architecture.get("description", "")
        code = architecture.get("code", "")

        if self.code_extraction == "forward_only":
            code_summary = _extract_forward_methods(code)
        elif self.code_extraction == "class_summary":
            code_summary = _extract_class_summary(code)
        else:
            code_summary = code

        if len(code_summary) > self.max_code_chars:
            code_summary = code_summary[: self.max_code_chars]

        return f"Architecture: {description}\n\nCode:\n{code_summary}"

    @staticmethod
    def _parse_retry_delay(err_str: str, default: float) -> float:
        match = re.search(r"retry\s*in\s*([\d.]+)\s*s", err_str, re.IGNORECASE)
        if match:
            try:
                return float(match.group(1)) + 1.0
            except ValueError:
                pass
        return default

    def _call_embed_api(self, text: str) -> Optional[np.ndarray]:
        self._init_clients()
        if not self._clients:
            return None

        n = len(self._clients)
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            idx = (self._current_client_idx + attempt) % n
            client = self._clients[idx]
            try:
                result = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=text,
                    config={"output_dimensionality": self.output_dimensionality},
                )
                self._current_client_idx = (idx + 1) % n
                return np.array(result.embeddings[0].values, dtype=np.float32)
            except Exception as e:
                last_err = e
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    wait = self._parse_retry_delay(err_str, default=self.retry_backoff ** attempt)
                else:
                    wait = self.retry_backoff ** attempt
                logger.warning(
                    "Gemini embed attempt %d/%d (key %d) failed: %s. Retrying in %.1fs",
                    attempt + 1, self.max_retries, idx, e, wait,
                )
                time.sleep(wait)

        logger.error("Gemini embed failed after %d attempts. Last error: %s", self.max_retries, last_err)
        return None

    def embed(self, architecture: Dict[str, Any]) -> Optional[np.ndarray]:
        """Return a unit-norm embedding for the architecture, or None on failure."""
        text = self._build_text(architecture)
        cache_key = hashlib.sha256(text.encode()).hexdigest()
        if cache_key in self._cache:
            return self._cache[cache_key]

        embedding = self._call_embed_api(text)
        if embedding is None:
            return None

        norm = np.linalg.norm(embedding)
        if norm > 1e-8:
            embedding = embedding / norm

        embedding = embedding.astype(np.float32)
        self._cache[cache_key] = embedding
        return embedding

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        if a.shape != b.shape:
            max_dim = max(len(a), len(b))
            a = np.pad(a, (0, max_dim - len(a)))
            b = np.pad(b, (0, max_dim - len(b)))
        norm_a = float(np.linalg.norm(a))
        norm_b = float(np.linalg.norm(b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
