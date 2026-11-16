"""
Orchestrator: runs the three agents and fuses their outputs into one KYC decision.

Design (see conversation):
  * Face-manipulation evidence  = visual agent + rPPG agent (both trained on FF++), weighted average
                                  of fake_prob over the agents that returned status == "ok".
  * Capture-pipeline evidence   = timing agent (virtual-camera check, different data/threat).
                                  It can only RAISE risk, never clear a video.
  * Skipped / errored agents are excluded and the weights re-normalised; the report says so.

Verdicts: "REAL" (pass), "REVIEW" (manual check / retry), "FAKE" (reject), "INCONCLUSIVE".
Nothing here is calibrated on a joint dataset: the weights and thresholds in OrchestratorConfig
are starting points and should be tuned once all agents can be run on shared evaluation videos.
"""
from __future__ import annotations
import subprocess
import sys
import json
from dataclasses import dataclass, field
from pathlib import Path

try:
    from .base import usable
except ImportError:
    from base import usable


@dataclass
class OrchestratorConfig:
    # Relative trust in the face agents (renormalised over agents that are usable).
    face_weights: dict = field(default_factory=lambda: {"visual": 0.6, "rppg": 0.4})
    face_fake_threshold: float = 0.50      # fused face score >= this  -> FAKE
    face_review_threshold: float = 0.30    # fused face score >= this  -> REVIEW
    strong_agent_threshold: float = 0.90   # any single face agent this sure -> at least REVIEW
    disagreement_gap: float = 0.50         # |visual - rppg| above this -> REVIEW
    timing_flag_threshold: float = 0.50    # timing fake_prob >= this -> capture risk flagged
    timing_strong_threshold: float = 0.90  # ... this high -> reported as strong capture risk


def fuse(results: dict, cfg: OrchestratorConfig | None = None) -> dict:
    """Pure fusion step. `results` maps agent name -> agent result dict. No models needed."""
    cfg = cfg or OrchestratorConfig()
    reasons: list[str] = []

    # ---- face evidence ------------------------------------------------------------
    face = {n: r for n, r in results.items() if n in cfg.face_weights and usable(r)}
    for n in cfg.face_weights:
        if n not in face:
            r = results.get(n, {})
            reasons.append(f"{n} agent not used ({r.get('status', 'missing')}"
                           f"{': ' + r['error'] if r.get('error') else ''}).")

    face_score = None
    if face:
        total_w = sum(cfg.face_weights[n] for n in face)
        face_score = sum(cfg.face_weights[n] * face[n]["fake_prob"] for n in face) / total_w
        if len(face) == 1:
            reasons.append(f"Only the {next(iter(face))} agent was available for face evidence.")

    # ---- face verdict -------------------------------------------------------------
    if face_score is None:
        verdict = "INCONCLUSIVE"
        reasons.append("No face-based agent produced a usable score.")
    elif face_score >= cfg.face_fake_threshold:
        verdict = "FAKE"
        reasons.append(f"Fused face score {face_score:.2f} >= {cfg.face_fake_threshold}.")
    elif face_score >= cfg.face_review_threshold:
        verdict = "REVIEW"
        reasons.append(f"Fused face score {face_score:.2f} is in the review band "
                       f"[{cfg.face_review_threshold}, {cfg.face_fake_threshold}).")
    else:
        verdict = "REAL"
        reasons.append(f"Fused face score {face_score:.2f} < {cfg.face_review_threshold}.")

    # A single very confident agent cannot be outvoted into a clean pass.
    if verdict == "REAL":
        strong = [n for n, r in face.items() if r["fake_prob"] >= cfg.strong_agent_threshold]
        if strong:
            verdict = "REVIEW"
            reasons.append(f"{', '.join(strong)} agent(s) strongly indicate fake "
                           f"(>= {cfg.strong_agent_threshold}) despite a low fused score.")
    # Strong disagreement between the two face agents: never auto-pass or auto-reject.
    if verdict in ("REAL", "FAKE") and len(face) == 2:
        probs = [r["fake_prob"] for r in face.values()]
        if abs(probs[0] - probs[1]) > cfg.disagreement_gap:
            verdict = "REVIEW"
            reasons.append("Visual and rPPG agents disagree strongly; sent to review.")

    # ---- capture-pipeline gate (timing) -------------------------------------------
    timing = results.get("capture_integrity", {})
    capture_risk = None
    if usable(timing):
        p = timing["fake_prob"]
        if p >= cfg.timing_strong_threshold:
            capture_risk = "HIGH"
        elif p >= cfg.timing_flag_threshold:
            capture_risk = "ELEVATED"
        else:
            capture_risk = "LOW"
        if capture_risk != "LOW":
            reasons.append(f"Capture-timing agent flags a possible virtual/injected camera "
                           f"(score {p:.2f}).")
            if verdict in ("REAL", "INCONCLUSIVE"):
                verdict = "REVIEW"
                reasons.append("Capture risk prevents an automatic pass.")
        else:
            reasons.append("Capture timing looks like a physical camera "
                           "(this does not clear the face evidence).")
    else:
        reasons.append(f"Capture-timing check not performed "
                       f"({timing.get('status', 'missing')}"
                       f"{': ' + timing['error'] if timing.get('error') else ''}).")

    return {
        "verdict": verdict,
        "face_score": face_score,
        "capture_risk": capture_risk,
        "agents_used": sorted(set(face) | ({"capture_integrity"} if usable(timing) else set())),
        "reasons": reasons,
        "agent_results": results,
        "config": cfg.__dict__,
    }


class Orchestrator:
    """Runs agents in their own isolated Python environments."""

    def __init__(
        self,
        models_dir=None,
        config=None,
        enabled=("visual", "rppg", "capture_integrity")
    ):
        self.config = config or OrchestratorConfig()
        self.enabled = tuple(enabled)

        self.agent_pythons = {
            "visual": Path(__file__).resolve().parent.parent
                      / "visual_env" / "Scripts" / "python.exe",

            "rppg": Path(__file__).resolve().parent.parent
                    / "rppg_env313" / "Scripts" / "python.exe",

            "capture_integrity": Path(__file__).resolve().parent.parent
                      / "agent3_env" / "Scripts" / "python.exe",
        }

        self.worker_path = Path(__file__).resolve().parent / "agent_worker.py"
        self.load_errors = {}

    def load(self):
        """Check that the required interpreters and worker exist."""

        for name in self.enabled:
            python = self.agent_pythons.get(name)

            if python is None:
                self.load_errors[name] = "Unknown agent"
            elif not python.is_file():
                self.load_errors[name] = (
                    f"Python environment not found: {python}"
                )

        if not self.worker_path.is_file():
            raise FileNotFoundError(
                f"Worker script not found: {self.worker_path}"
            )

        return self

    def _run_agent(self, name, video_path, video_id, metadata_csv=None):
        python = self.agent_pythons[name]

        command = [
            str(python),
            str(self.worker_path),
            name,
            str(video_path),
            str(metadata_csv or ""),
            str(video_id or "")
        ]

        completed = subprocess.run(
            command,
            cwd=str(self.worker_path.parent),
            capture_output=True,
            text=True,
            timeout=900
        )

        # Find the structured result, ignoring other stdout messages.
        for line in reversed(completed.stdout.splitlines()):
            if line.startswith("__AGENT_RESULT__"):
                return json.loads(
                    line[len("__AGENT_RESULT__"):]
                )

            if line.startswith("__AGENT_ERROR__"):
                error_data = json.loads(
                    line[len("__AGENT_ERROR__"):]
                )
                raise RuntimeError(
                    error_data.get("traceback", error_data["error"])
                )

        if completed.returncode != 0:
            raise RuntimeError(
                completed.stderr[-3000:] or
                completed.stdout[-3000:] or
                f"Agent exited with code {completed.returncode}"
            )

        raise RuntimeError(
            "Agent did not return a valid JSON result.\n"
            + completed.stdout[-3000:]
        )

    def analyze(self, video_path, metadata_csv=None, video_id=None):
        if not self.load_errors:
            self.load()

        vid = video_id or Path(str(video_path)).stem
        results = {}

        for name in self.enabled:
            if name in self.load_errors:
                results[name] = {
                    "agent": name,
                    "video_id": vid,
                    "fake_prob": None,
                    "confidence": None,
                    "status": "error",
                    "evidence": {},
                    "error": self.load_errors[name]
                }
                continue

            try:
                results[name] = self._run_agent(
                    name,
                    video_path,
                    vid,
                    metadata_csv
                )

            except Exception as exc:
                results[name] = {
                    "agent": name,
                    "video_id": vid,
                    "fake_prob": None,
                    "confidence": None,
                    "status": "error",
                    "evidence": {},
                    "error": f"{type(exc).__name__}: {str(exc)[:1000]}"
                }

        report = fuse(results, self.config)
        report["video_id"] = vid

        return report



if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--csv", default=None, help="timing metadata CSV for the timing agent")
    args = ap.parse_args()
    report = Orchestrator().load().analyze(args.video, metadata_csv=args.csv)
    print(json.dumps(report, indent=2, default=str))