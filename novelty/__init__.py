"""Redundancy filtering (LLM-as-a-Judge) for the HypoExplore framework.

Two-stage redundancy filter:
  Stage 1 - embedding-based retrieval of top-k similar archived concepts
  Stage 2 - an LLM judge that returns a binary novel/duplicate verdict.
"""

from novelty.intra_judge import IntraNoveltyJudge, IntraJudgment

__all__ = ["IntraNoveltyJudge", "IntraJudgment"]
