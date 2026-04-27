"""Redundancy Filtering Agent (LLM-as-a-Judge).

Binary novelty gate:
  Stage 1: embed the candidate concept and retrieve the top-k most similar
           archived concepts via cosine similarity (Gemini text embedding).
  Stage 2: ask an LLM judge to decide NEW vs DUPLICATE given the candidate
           and its top-k neighbors, returning a structured JSON verdict.

The judge maintains a growing archive of accepted concepts which is
persisted to disk between runs.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from novelty.gemini_embed import GeminiEmbedder

logger = logging.getLogger(__name__)

# Retry settings for the LLM judge call (Gemini-side 429 / quota etc.)
INTRA_JUDGE_MAX_RETRIES = 10
INTRA_JUDGE_RETRY_DELAY = 5.0


# ============================================================================
# Data classes
# ============================================================================

@dataclass
class IntraJudgment:
    """Result of a single redundancy-filter verdict."""
    novel: bool
    reasoning: str = ""
    most_similar_to: Optional[str] = None
    similarity_score: float = 0.0
    shared_principles: str = ""
    new_contribution: str = ""
    system_prompt: str = ""
    user_prompt: str = ""
    raw_response: str = ""


def _build_user_prompt(
    candidate: Dict[str, Any],
    neighbors: List[Tuple[str, float, Dict[str, Any]]],
) -> str:
    """Build the user prompt with the candidate and its top-k neighbors."""
    code = candidate.get("code", "") or "(no code)"
    parts = [
        "## Candidate Architecture\n",
        f"**Node ID:** {candidate.get('node_id', 'unknown')}",
        f"**Title:** {candidate.get('title', 'unknown')}",
        f"**Description:** {candidate.get('description', 'N/A')}",
        f"\n**Code:**\n```\n{code}\n```\n",
    ]

    if neighbors:
        parts.append("## Most Similar Archive Entries\n")
        for node_id, sim, meta in neighbors:
            n_code = meta.get("code", "") or "(no code)"
            parts.append(f"### {node_id} (cosine similarity: {sim:.4f})")
            parts.append(f"**Title:** {meta.get('title', 'unknown')}")
            parts.append(f"**Description:** {meta.get('description', 'N/A')}")
            parts.append(f"\n**Code:**\n```\n{n_code}\n```\n")

    parts.append(
        "Based on the above, is the candidate a NEW concept or a DUPLICATE "
        "of an already-seen architecture? Return JSON only."
    )
    return "\n".join(parts)


# ============================================================================
# IntraNoveltyJudge
# ============================================================================

class IntraNoveltyJudge:
    """Binary novelty gate using embedding retrieval + LLM judge.

    Maintains a growing archive of accepted architectures. For each new
    candidate, retrieves the top-k most similar entries and asks an LLM
    to make a binary novel/duplicate decision.
    """

    def __init__(
        self,
        system_prompt: str,
        judge_model: str = "gpt-5-mini",
        judge_temperature: float = 0.1,
        top_k: int = 3,
        provider: str = "openai",
        output_dimensionality: int = 256,
    ) -> None:
        self.judge_model = judge_model
        self.judge_temperature = judge_temperature
        self.top_k = top_k
        self.provider = provider.lower().strip()
        self._system_prompt = system_prompt

        self._embedder = GeminiEmbedder(
            output_dimensionality=output_dimensionality,
            code_extraction="class_summary",
        )

        # Archive: list of (node_id, embedding, metadata)
        self._archive: List[Tuple[str, np.ndarray, Dict[str, Any]]] = []

        self._openai_client = None
        self._gemini_clients: List[Any] = []
        self._gemini_client_idx = 0

    # ------------------------------------------------------------------
    # LLM client setup
    # ------------------------------------------------------------------

    def _get_openai_client(self):
        if self._openai_client is None:
            try:
                if not os.getenv("OPENAI_API_KEY"):
                    try:
                        from dotenv import load_dotenv
                        load_dotenv("test.env")
                        load_dotenv(".env")
                    except ImportError:
                        pass

                from openai import OpenAI
                import httpx

                self._openai_client = OpenAI(
                    timeout=httpx.Timeout(120.0, connect=10.0),
                    max_retries=2,
                )
            except (ImportError, Exception) as e:
                logger.warning("Failed to initialize OpenAI client: %s", e)
                self._openai_client = None
        return self._openai_client

    _GOOGLE_API_KEY_ENV_VARS = [
        "GOOGLE_API_KEY",
        *[f"GOOGLE_API_KEY{i}" for i in range(1, 21)],
    ]

    def _init_gemini_clients(self) -> None:
        if self._gemini_clients:
            return
        try:
            from dotenv import load_dotenv
            repo_root = Path(__file__).resolve().parent.parent
            for env_file in ("test.env", ".env"):
                env_path = repo_root / env_file
                if env_path.exists():
                    load_dotenv(dotenv_path=env_path, override=False)
        except ImportError:
            pass

        seen: set = set()
        for var in self._GOOGLE_API_KEY_ENV_VARS:
            key = os.getenv(var)
            if key and key not in seen:
                seen.add(key)
                try:
                    from google import genai
                    self._gemini_clients.append(genai.Client(api_key=key))
                    logger.debug("IntraJudge: client from %s", var)
                except Exception as e:
                    logger.warning("Failed to create Gemini client from %s: %s", var, e)

        if self._gemini_clients:
            n = len(self._gemini_clients)
            logger.info("IntraJudge: %d API key(s) loaded for rotation", n)
            print(f"IntraJudge: {n} API key(s) loaded for rotation", flush=True)
        else:
            logger.warning("No GOOGLE_API_KEY* set; Gemini judge unavailable")

    def _rotate_gemini_client(self) -> None:
        if len(self._gemini_clients) <= 1:
            return
        self._gemini_client_idx = (self._gemini_client_idx + 1) % len(self._gemini_clients)
        logger.info(
            "IntraJudge: rotated to API key %d/%d",
            self._gemini_client_idx + 1, len(self._gemini_clients),
        )

    # ------------------------------------------------------------------
    # Embedding + retrieval
    # ------------------------------------------------------------------

    def _embed(self, candidate: Dict[str, Any]) -> Optional[np.ndarray]:
        return self._embedder.embed({
            "description": candidate.get("description", ""),
            "code": candidate.get("code", ""),
        })

    def _retrieve_top_k(
        self,
        emb: np.ndarray,
        k: int = 3,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        if not self._archive:
            return []
        sims = [
            (node_id, self._embedder.cosine_similarity(emb, arch_emb), meta)
            for node_id, arch_emb, meta in self._archive
        ]
        sims.sort(key=lambda x: -x[1])
        return sims[:k]

    # ------------------------------------------------------------------
    # LLM judge call
    # ------------------------------------------------------------------

    def _call_llm(
        self,
        candidate: Dict[str, Any],
        neighbors: List[Tuple[str, float, Dict[str, Any]]],
    ) -> IntraJudgment:
        system_prompt = self._system_prompt
        user_prompt = _build_user_prompt(candidate, neighbors)

        most_similar_id = neighbors[0][0] if neighbors else None
        most_similar_sim = neighbors[0][1] if neighbors else 0.0

        if self.provider == "gemini":
            raw_text = self._call_gemini(system_prompt, user_prompt)
        else:
            raw_text = self._call_openai(system_prompt, user_prompt)

        if raw_text is None:
            logger.warning("LLM client unavailable, defaulting to novel=True")
            return IntraJudgment(
                novel=True,
                reasoning="LLM unavailable, defaulting to novel",
                most_similar_to=most_similar_id,
                similarity_score=most_similar_sim,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                raw_response="",
            )

        try:
            data = self._parse_json(raw_text)
            return IntraJudgment(
                novel=bool(data.get("novel", True)),
                reasoning=str(data.get("reasoning", "")),
                most_similar_to=data.get("most_similar_to") or most_similar_id,
                similarity_score=most_similar_sim,
                shared_principles=str(data.get("shared_principles", "")),
                new_contribution=str(data.get("new_contribution", "")),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                raw_response=raw_text,
            )
        except Exception as e:
            logger.warning("LLM judge call failed: %s, defaulting to novel=True", e)
            return IntraJudgment(
                novel=True,
                reasoning=f"LLM call failed: {e}, defaulting to novel",
                most_similar_to=most_similar_id,
                similarity_score=most_similar_sim,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                raw_response="",
            )

    def _call_openai(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        client = self._get_openai_client()
        if client is None:
            return None

        from genai.openai_service import _is_reasoning_model

        kwargs = {
            "model": self.judge_model,
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if not _is_reasoning_model(self.judge_model):
            kwargs["temperature"] = self.judge_temperature

        response = client.responses.create(**kwargs)
        raw_text = ""
        for item in response.output:
            if hasattr(item, "content") and item.content:
                for block in item.content:
                    if hasattr(block, "text"):
                        raw_text += block.text
        return raw_text

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        self._init_gemini_clients()
        if not self._gemini_clients:
            return None

        from google.genai import types

        config = types.GenerateContentConfig(system_instruction=system_prompt)
        if self.judge_temperature is not None:
            config.temperature = self.judge_temperature

        total_attempts = INTRA_JUDGE_MAX_RETRIES * len(self._gemini_clients)
        last_exc: Optional[Exception] = None

        for attempt in range(1, total_attempts + 1):
            client = self._gemini_clients[self._gemini_client_idx]
            try:
                response = client.models.generate_content(
                    model=self.judge_model,
                    contents=user_prompt,
                    config=config,
                )
                return response.text
            except Exception as exc:
                exc_str = str(exc).lower()
                exc_name = type(exc).__name__.lower()
                is_transient = (
                    any(kw in exc_name for kw in ("timeout", "connection", "unavailable", "resource", "deadline"))
                    or any(kw in exc_str for kw in ("429", "500", "503", "quota", "rate", "timeout"))
                )
                if not is_transient:
                    raise
                last_exc = exc
                if attempt < total_attempts:
                    self._rotate_gemini_client()
                    delay = INTRA_JUDGE_RETRY_DELAY * (2 ** ((attempt - 1) // len(self._gemini_clients)))
                    match = re.search(r"retry\s+in\s+([\d.]+)\s*s", exc_str, re.IGNORECASE)
                    if match:
                        try:
                            delay = float(match.group(1)) + 1.0
                        except ValueError:
                            pass
                    logger.warning(
                        "[IntraJudge] %s on attempt %d/%d -- rotating key & retrying in %.1fs: %s",
                        type(exc).__name__, attempt, total_attempts, delay, exc,
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        "[IntraJudge] %s on attempt %d/%d -- giving up: %s",
                        type(exc).__name__, attempt, total_attempts, exc,
                    )
        if last_exc:
            raise last_exc
        return None

    @staticmethod
    def _parse_json(text: str) -> Dict[str, Any]:
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        logger.warning("No JSON found in LLM response")
        return {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def judge(self, candidate: Dict[str, Any]) -> IntraJudgment:
        """Decide whether the candidate is novel relative to the archive."""
        if not self._archive:
            return IntraJudgment(
                novel=True,
                reasoning="First node in archive, automatically novel.",
                most_similar_to=None,
                similarity_score=0.0,
            )

        emb = self._embed(candidate)
        if emb is None:
            return IntraJudgment(
                novel=True,
                reasoning="Embedder unavailable, defaulting to novel",
                most_similar_to=None,
                similarity_score=0.0,
            )

        neighbors = self._retrieve_top_k(emb, k=self.top_k)
        return self._call_llm(candidate, neighbors)

    def add_to_archive(
        self,
        candidate: Dict[str, Any],
        embedding: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Register a processed node in the archive."""
        if embedding is None:
            embedding = self._embed(candidate)
        if embedding is None:
            return None

        node_id = candidate.get("node_id", "unknown")
        metadata = {
            "title": candidate.get("title", ""),
            "description": candidate.get("description", ""),
            "code": candidate.get("code", ""),
        }
        self._archive.append((node_id, embedding, metadata))
        return embedding

    def save_archive(self, filepath: str) -> None:
        data = [
            {"node_id": node_id, "embedding": emb.tolist(), "metadata": meta}
            for node_id, emb, meta in self._archive
        ]
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info("Saved intra-judge archive with %d entries to %s", len(data), filepath)

    def load_archive(self, filepath: str) -> None:
        path = Path(filepath)
        if not path.exists():
            logger.info("No intra-judge archive found at %s", filepath)
            return
        try:
            with open(path, "r") as f:
                data = json.load(f)
            self._archive = [
                (
                    entry["node_id"],
                    np.array(entry["embedding"], dtype=np.float32),
                    entry.get("metadata", {}),
                )
                for entry in data
            ]
            logger.info(
                "Loaded intra-judge archive with %d entries from %s",
                len(self._archive), filepath,
            )
        except Exception as e:
            logger.warning("Failed to load intra-judge archive: %s", e)
            self._archive = []
