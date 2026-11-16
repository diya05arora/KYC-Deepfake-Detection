"""
Shared interface for all KYC deepfake-detection agents (visual, rPPG, timing).

Every agent returns the same dict, so the orchestrator never needs to know how an agent
works internally:

    {
      "agent":      "rppg",          # agent name
      "video_id":   "001",
      "fake_prob":  0.83 | None,     # P(fake) in [0, 1]; None if no usable score
      "confidence": 0.76 | None,     # how reliable this score is, in [0, 1] (not P(fake))
      "status":     "ok" | "skipped" | "error",
      "evidence":   {...},           # agent-specific details, JSON-serialisable
      "error":      "..."            # optional, only when something failed
    }

Rules the orchestrator relies on:
  * Only results with status == "ok" are used for fusion.
  * "skipped" = the agent could not assess this video (no face, no metadata, weak signal).
    That is NOT evidence of fraud and must not be counted as FAKE or REAL.
  * "error" = unexpected failure (bug, missing model file).
  * analyze() must never raise; failures are reported through status.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

VALID_STATUSES = ("ok", "skipped", "error")


class Agent(ABC):
    """Base class for all agents."""

    #: short unique id, e.g. "visual", "rppg", "timing"
    name: str = "base"

    @abstractmethod
    def load(self) -> "Agent":
        """Load model files into memory. Must return self so calls can be chained."""

    @abstractmethod
    def _analyze(self, video_path: str, video_id: str | None = None, **context: Any) -> dict:
        """Agent-specific logic. Return a result dict (see module docstring)."""

    def analyze(self, video_path: str | Path, video_id: str | None = None, **context: Any) -> dict:
        """Public entry point: calls _analyze, then guarantees a well-formed result.

        `context` carries optional extra inputs (e.g. metadata_csv= for the timing agent);
        agents that don't need them simply ignore them.
        """
        vid = video_id or Path(str(video_path)).stem
        try:
            result = self._analyze(str(video_path), video_id=vid, **context)
        except Exception as exc:  # last-resort safety net
            result = {
                "status": "error",
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            }
        return self._normalize(result, vid)

    # ------------------------------------------------------------------
    def _normalize(self, result: dict, video_id: str) -> dict:
        out = {
            "agent": self.name,
            "video_id": video_id,
            "fake_prob": None,
            "confidence": None,
            "status": "error",
            "evidence": {},
        }
        out.update(result or {})
        out["agent"] = self.name  # an agent cannot rename itself

        out["fake_prob"] = _unit_or_none(out.get("fake_prob"))
        out["confidence"] = _unit_or_none(out.get("confidence"))

        if out["status"] not in VALID_STATUSES:
            out["status"] = "error"
            out["error"] = f"invalid status: {result.get('status')!r}"
        # An "ok" result without a usable score is not ok.
        if out["status"] == "ok" and out["fake_prob"] is None:
            out["status"] = "error"
            out["error"] = "status was 'ok' but fake_prob is missing or not finite"
        return out


def _unit_or_none(value) -> float | None:
    """Return float in [0, 1], or None if missing / NaN / out of range."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v < 0.0 or v > 1.0:
        return None
    return v


def usable(result: dict) -> bool:
    """True if the orchestrator may use this result for fusion."""
    return result.get("status") == "ok" and result.get("fake_prob") is not None