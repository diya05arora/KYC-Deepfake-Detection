"""
Orchestrator: runs the three agents and fuses their outputs into ONE binary KYC decision.

Output verdict is always "REAL" or "FAKE" (no REVIEW / INCONCLUSIVE), plus a separate flag
`virtually_injected` (True / False / None when no timing log was available).

Fusion (all in `fuse`, which is pure and needs no models)
---------------------------------------------------------
  1. Threshold anchoring. Each agent was tuned at its own operating point (visual 0.38,
     rPPG 0.295, capture-integrity 0.50), so raw probabilities are not comparable. Every score is
     mapped piecewise-linearly so the agent's OWN threshold becomes 0.5
     (0 -> 0, threshold -> 0.5, 1 -> 1). 0.5 now means "exactly at this agent's decision boundary".
  2. Weighted vote. Every agent gets a weight = its share of the decision:
         final_score = sum(w_i * anchored_i) / sum(w_i)      over agents that produced a result
     Skipped / errored agents (no face, no timing CSV, ...) are left out and the remaining weights
     are re-normalised, so their share is redistributed, never counted as evidence either way.
     final_score >= fake_threshold (0.5)  ->  FAKE, otherwise REAL.
  3. Injection override. A virtual camera is a failed capture even if the face is genuine, and a
     weighted average would let two "real face" agents outvote it. So a very confident timing
     score (raw >= timing_override_threshold, default 0.90) on a timing log that looks like the
     training data forces FAKE. Set it to None to disable and rely on the weighted vote alone.
  4. No usable agent at all -> `no_evidence_verdict` (default "FAKE": fail closed).

Default weights are starting points based on each agent's reliability, not fitted on a joint
dataset: visual (FF++ test acc 99%), capture-integrity (95.5% CV, but only 45 training videos),
rPPG (93.6%, and it often cannot extract a signal from fakes). Tune them on a VALIDATION set with
`evaluate_orchestrator.py --tune-weights`, then evaluate on a separate test set.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    from .base import usable
except ImportError:
    from base import usable

HERE = Path(__file__).resolve().parent
AGENTS = ("visual", "rppg", "capture_integrity")
FACE_AGENTS = ("visual", "rppg")
CAPTURE_AGENT = "capture_integrity"


@dataclass
class OrchestratorConfig:
    # Share of the final decision each agent controls (re-normalised over agents that ran).
    weights: dict = field(default_factory=lambda: {
        "visual": 0.45, "rppg": 0.25, "capture_integrity": 0.30})
    # Each agent's own tuned operating point (used only if the agent did not report it).
    agent_thresholds: dict = field(default_factory=lambda: {
        "visual": 0.38, "rppg": 0.295, "capture_integrity": 0.50})
    fake_threshold: float = 0.50            # final weighted (anchored) score >= this -> FAKE
    timing_flag_threshold: float = 0.50     # timing prob >= this -> virtually_injected = True
    timing_strong_threshold: float = 0.90   # ... this high -> capture_risk "HIGH"
    timing_override_threshold: float | None = 0.90   # raw timing prob >= this forces FAKE
    timing_max_ood_features: int = 3        # more out-of-training-range timing features than this
                                            # -> timing log unreliable, override not applied
    no_evidence_verdict: str = "FAKE"       # when no agent produced a usable score


def anchor(p: float, threshold: float) -> float:
    """Map raw probability p so that the agent's own decision threshold becomes 0.5."""
    t = min(max(float(threshold), 1e-6), 1 - 1e-6)
    p = min(max(float(p), 0.0), 1.0)
    return p / (2 * t) if p < t else 0.5 + (p - t) / (2 * (1 - t))


def _agent_threshold(name: str, result: dict, cfg: OrchestratorConfig) -> float:
    t = (result.get("evidence") or {}).get("decision_threshold")
    return float(t) if isinstance(t, (int, float)) and 0 < t < 1 else cfg.agent_thresholds[name]


def _not_used_reason(name: str, r: dict) -> str:
    return (f"{name} agent not used ({r.get('status', 'missing')}"
            f"{': ' + str(r['error']) if r.get('error') else ''}).")


def fuse(results: dict, cfg: OrchestratorConfig | None = None) -> dict:
    """Pure fusion step. `results` maps agent name -> agent result dict. No models needed."""
    cfg = cfg or OrchestratorConfig()
    reasons: list[str] = []

    # ---- 1. anchored scores of the agents that produced a usable result ---------------
    used = {n: r for n, r in results.items()
            if n in cfg.weights and cfg.weights[n] > 0 and usable(r)}
    for n in cfg.weights:
        if n not in used:
            reasons.append(_not_used_reason(n, results.get(n, {})))
    anchored = {n: anchor(r["fake_prob"], _agent_threshold(n, r, cfg)) for n, r in used.items()}

    # ---- 2. weighted vote ------------------------------------------------------------
    total_w = sum(cfg.weights[n] for n in anchored)
    shares = {n: cfg.weights[n] / total_w for n in anchored} if total_w else {}
    contributions = {n: shares[n] * anchored[n] for n in anchored}   # points toward the final score
    final_score = sum(contributions.values()) if anchored else None

    face_w = sum(cfg.weights[n] for n in anchored if n in FACE_AGENTS)
    face_score = (sum(cfg.weights[n] * anchored[n] for n in anchored if n in FACE_AGENTS) / face_w
                  if face_w else None)

    if final_score is None:
        verdict = cfg.no_evidence_verdict
        reasons.append(f"No agent produced a usable score; defaulting to {verdict}.")
    else:
        verdict = "FAKE" if final_score >= cfg.fake_threshold else "REAL"
        parts = ", ".join(f"{n} {anchored[n]:.2f}x{shares[n]:.2f}" for n in anchored)
        reasons.append(f"Weighted score {final_score:.3f} ({parts}) "
                       f"{'>=' if verdict == 'FAKE' else '<'} {cfg.fake_threshold} -> {verdict}.")

    # ---- virtual-injection flag + override ---------------------------------------------
    timing = results.get(CAPTURE_AGENT, {})
    virtually_injected = capture_risk = timing_prob = None
    if usable(timing):
        timing_prob = p = timing["fake_prob"]
        ood = (timing.get("evidence") or {}).get("features_outside_training_range") or []
        reliable = len(ood) <= cfg.timing_max_ood_features
        capture_risk = ("HIGH" if p >= cfg.timing_strong_threshold
                        else "ELEVATED" if p >= cfg.timing_flag_threshold else "LOW")
        virtually_injected = capture_risk != "LOW"
        if virtually_injected:
            reasons.append(f"Capture-timing agent indicates a virtual/injected camera "
                           f"(score {p:.2f}, risk {capture_risk}).")
        if (verdict == "REAL" and cfg.timing_override_threshold is not None
                and p >= cfg.timing_override_threshold):
            if reliable:
                verdict = "FAKE"
                reasons.append(f"Injection override: timing score {p:.2f} >= "
                               f"{cfg.timing_override_threshold} rejects despite the face evidence.")
            else:
                reasons.append(f"Injection override skipped: {len(ood)} timing features are "
                               f"outside the training range (unreliable log).")
    capture_verified = virtually_injected is not None
    if not capture_verified:
        reasons.append("Capture could not be verified (no usable timing result).")

    return {
        "verdict": verdict,                        # "REAL" or "FAKE" only
        "is_fake": verdict == "FAKE",
        "virtually_injected": virtually_injected,  # True / False / None (not assessed)
        "capture_verified": capture_verified,
        "capture_risk": capture_risk,              # HIGH / ELEVATED / LOW / None
        "timing_score": timing_prob,
        "final_score": final_score,                # weighted, anchored; 0.5 == decision boundary
        "face_score": face_score,                  # visual+rPPG only (informational)
        "anchored_scores": anchored,
        "weight_shares": shares,                   # each agent's effective share of the decision
        "contributions": contributions,            # each agent's points in final_score
        "agents_used": sorted(anchored),
        "reasons": reasons,
        "agent_results": results,
        "config": cfg.__dict__,
    }


# ======================================================================================
# Runner
# ======================================================================================
def _interpreter(env_dir: str) -> Path:
    root = HERE.parent / env_dir
    for rel in ("Scripts/python.exe", "bin/python"):
        if (root / rel).is_file():
            return root / rel
    return root / "Scripts" / "python.exe"   # reported in the error message if missing


@contextlib.contextmanager
def _in_dir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class Orchestrator:
    """Runs the agents and fuses them.

    mode="subprocess": each agent runs in its own virtualenv (see README) via agent_worker.py.
    mode="inprocess" : agents are loaded once in this interpreter (fast for batch evaluation; needs
                       all agent dependencies installed in one environment).
    mode="auto"      : subprocess if all three agent interpreters exist, else inprocess.
    Interpreters can be overridden with KYC_PYTHON_VISUAL / _RPPG / _CAPTURE_INTEGRITY.
    """

    def __init__(self, models_dir=None, config=None,
                 enabled=("visual", "rppg", "capture_integrity"), mode="auto"):
        self.config = config or OrchestratorConfig()
        self.enabled = tuple(enabled)
        self.models_dir = models_dir
        self.agent_pythons = {
            "visual": Path(os.environ.get("KYC_PYTHON_VISUAL", _interpreter("visual_env"))),
            "rppg": Path(os.environ.get("KYC_PYTHON_RPPG", _interpreter("rppg_env313"))),
            "capture_integrity": Path(os.environ.get("KYC_PYTHON_CAPTURE_INTEGRITY",
                                                     _interpreter("agent3_env"))),
        }
        if mode == "auto":
            mode = ("subprocess" if all(self.agent_pythons[n].is_file() for n in self.enabled)
                    else "inprocess")
        if mode not in ("subprocess", "inprocess"):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.worker_path = HERE / "agent_worker.py"
        self.load_errors = {}
        self._agents = {}
        self._loaded = False

    # ---- loading ---------------------------------------------------------------------
    def load(self):
        if self._loaded:
            return self
        self._loaded = True
        if self.mode == "subprocess":
            for name in self.enabled:
                python = self.agent_pythons.get(name)
                if python is None:
                    self.load_errors[name] = "Unknown agent"
                elif not python.is_file():
                    self.load_errors[name] = f"Python environment not found: {python}"
            if not self.worker_path.is_file():
                raise FileNotFoundError(f"Worker script not found: {self.worker_path}")
        else:
            for name in self.enabled:
                try:
                    self._agents[name] = self._load_inprocess(name)
                except Exception as exc:
                    self.load_errors[name] = f"{type(exc).__name__}: {str(exc)[:500]}"
        return self

    def _load_inprocess(self, name):
        # visual.py rebuilds its .pt checkpoint from a cwd-relative folder at import time, and
        # the agents resolve their model files from their own directory, so import from HERE.
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        kw = {"models_dir": self.models_dir} if self.models_dir else {}
        with _in_dir(HERE):
            if name == "visual":
                from visual import VisualAgent as cls
            elif name == "rppg":
                from rppg import RPPGAgent as cls
            elif name == "capture_integrity":
                from capture_integrity import TimingAgent as cls
            else:
                raise ValueError(f"Unknown agent: {name}")
            return cls(**kw).load()

    # ---- running a single agent --------------------------------------------------------
    def _run_agent(self, name, video_path, video_id, metadata_csv=None):
        if self.mode == "inprocess":
            ctx = {"metadata_csv": metadata_csv} if name == "capture_integrity" else {}
            return self._agents[name].analyze(video_path, video_id=video_id, **ctx)

        command = [str(self.agent_pythons[name]), str(self.worker_path), name,
                   str(video_path), str(metadata_csv or ""), str(video_id or "")]
        completed = subprocess.run(command, cwd=str(self.worker_path.parent),
                                   capture_output=True, text=True, timeout=900)
        for line in reversed(completed.stdout.splitlines()):
            if line.startswith("__AGENT_RESULT__"):
                return json.loads(line[len("__AGENT_RESULT__"):])
            if line.startswith("__AGENT_ERROR__"):
                err = json.loads(line[len("__AGENT_ERROR__"):])
                raise RuntimeError(err.get("traceback", err["error"]))
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr[-3000:] or completed.stdout[-3000:]
                               or f"Agent exited with code {completed.returncode}")
        raise RuntimeError("Agent did not return a valid JSON result.\n" + completed.stdout[-3000:])

    @staticmethod
    def _error_result(name, vid, message):
        return {"agent": name, "video_id": vid, "fake_prob": None, "confidence": None,
                "status": "error", "evidence": {}, "error": message}

    def run_agents(self, video_path, metadata_csv=None, video_id=None) -> dict:
        """Run every enabled agent; returns {agent_name: result}. Never raises."""
        self.load()
        vid = video_id or Path(str(video_path)).stem
        results = {}
        for name in self.enabled:
            if name in self.load_errors:
                results[name] = self._error_result(name, vid, self.load_errors[name])
                continue
            try:
                results[name] = self._run_agent(name, video_path, vid, metadata_csv)
            except Exception as exc:
                results[name] = self._error_result(name, vid,
                                                   f"{type(exc).__name__}: {str(exc)[:1000]}")
        return results

    def analyze(self, video_path, metadata_csv=None, video_id=None):
        vid = video_id or Path(str(video_path)).stem
        report = fuse(self.run_agents(video_path, metadata_csv, vid), self.config)
        report["video_id"] = vid
        return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--csv", default=None, help="timing metadata CSV for the capture-integrity agent")
    ap.add_argument("--mode", default="auto", choices=["auto", "subprocess", "inprocess"])
    args = ap.parse_args()
    report = Orchestrator(mode=args.mode).load().analyze(args.video, metadata_csv=args.csv)
    print(json.dumps(report, indent=2, default=str))
