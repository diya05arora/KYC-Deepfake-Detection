"""
Agent 3 - capture-timing agent (virtual-camera / injected-stream detector).

Uses the "Combined" feature set from agent3.ipynb (8 timing + 6 visual features):
  * timing: interval statistics from the per-frame timing log CSV (`inter_frame_interval_ms`);
  * visual: brightness / sharpness / frame-difference statistics from the video file.
`get_stats`, the interval block of `extract_csv_features` and `extract_video_features` are
copied verbatim from the notebook. The saved logistic-regression pipeline is then applied.

Scope: this agent detects "was this stream produced by a virtual camera / software pipeline
with a different frame cadence", NOT whether the face is manipulated. Its input must come
from the SAME capture/logging procedure used to build the training data.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

try:
    from .base import Agent
except ImportError:
    from base import Agent

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODEL_NAME = "agent3_timing_classifier.joblib"
METADATA_NAME = "agent3_timing_metadata.json"
MIN_INTERVALS = 30          # shorter logs give unstable statistics

TIMING_FEATURES = [
    "interval_mean", "interval_std", "interval_median", "interval_p95",
    "interval_cv", "intervals_above_50ms", "intervals_above_100ms", "intervals_below_15ms",
]
VISUAL_FEATURES = [
    "brightness_mean", "brightness_std", "sharpness_mean", "sharpness_std",
    "frame_diff_mean", "frame_diff_std",
]
COMBINED_FEATURES = TIMING_FEATURES + VISUAL_FEATURES   # order used in notebook Cell 21

# --------------------------------------------------------------------------------------
# BEGIN verbatim agent3.ipynb code (feature extraction cell)
# --------------------------------------------------------------------------------------
# Helper function for numerical statistics
def get_stats(values, prefix):
    values = pd.to_numeric(
        pd.Series(values), errors="coerce"
    ).dropna()

    if len(values) == 0:
        return {
            prefix + "_mean": np.nan,
            prefix + "_std": np.nan,
            prefix + "_median": np.nan,
            prefix + "_min": np.nan,
            prefix + "_max": np.nan,
            prefix + "_p95": np.nan
        }

    return {
        prefix + "_mean": values.mean(),
        prefix + "_std": values.std(),
        prefix + "_median": values.median(),
        prefix + "_min": values.min(),
        prefix + "_max": values.max(),
        prefix + "_p95": values.quantile(0.95)
    }


def extract_interval_features(csv_path):
    # Same logic as the interval block of extract_csv_features() in the notebook.
    df = pd.read_csv(csv_path)

    # Remove accidental spaces from column names
    df.columns = df.columns.str.strip()

    features = {}

    # Frame interval is the essential timing feature
    if "inter_frame_interval_ms" not in df.columns:
        raise ValueError("inter_frame_interval_ms column missing")

    intervals = pd.to_numeric(
        df["inter_frame_interval_ms"], errors="coerce"
    ).dropna()

    features.update(get_stats(intervals, "interval"))

    features["interval_cv"] = (
        intervals.std() / intervals.mean()
        if len(intervals) > 1 and intervals.mean() != 0
        else np.nan
    )

    features["intervals_above_50ms"] = (
        (intervals > 50).mean() if len(intervals) else np.nan
    )

    features["intervals_above_100ms"] = (
        (intervals > 100).mean() if len(intervals) else np.nan
    )

    features["intervals_below_15ms"] = (
        (intervals < 15).mean() if len(intervals) else np.nan
    )
    return features, len(intervals)

# Extract video features
def extract_video_features(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    features = {}

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    duration = (
        total_frames / fps
        if fps > 0 else np.nan
    )

    file_size = os.path.getsize(video_path)

    features["video_fps"] = fps
    features["video_frame_count"] = total_frames
    features["video_width"] = width
    features["video_height"] = height
    features["video_duration"] = duration
    features["video_size_mb"] = file_size / (1024 * 1024)

    features["estimated_bitrate_kbps"] = (
        (file_size * 8 / 1000) / duration
        if duration and duration > 0 else np.nan
    )

    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    features["video_codec"] = "".join(
        [chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)]
    )

    brightness = []
    sharpness = []
    frame_differences = []

    previous_frame = None

    # Sample approximately 60 frames per video
    step = max(1, int(total_frames // 60))

    frame_number = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        if frame_number % step == 0:

            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

            brightness.append(np.mean(gray))

            sharpness.append(
                cv2.Laplacian(
                    gray, cv2.CV_64F
                ).var()
            )

            if previous_frame is not None:
                difference = np.mean(
                    cv2.absdiff(gray, previous_frame)
                )
                frame_differences.append(difference)

            previous_frame = gray

        frame_number += 1

    cap.release()

    features.update(get_stats(brightness, "brightness"))
    features.update(get_stats(sharpness, "sharpness"))
    features.update(get_stats(frame_differences, "frame_diff"))

    return features
# --------------------------------------------------------------------------------------
# END verbatim notebook code
# --------------------------------------------------------------------------------------


def _f(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


class TimingAgent(Agent):
    name = "capture_integrity"

    def __init__(self, models_dir: Path | str | None = None):
        self.models_dir = Path(models_dir) if models_dir else MODELS_DIR
        self.model = None
        self.feature_columns = None
        self.threshold = 0.5
        self.metadata = {}

    def load(self) -> "TimingAgent":
        self.model = joblib.load(self.models_dir / MODEL_NAME)
        with open(self.models_dir / METADATA_NAME, encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.feature_columns = list(self.metadata["feature_columns"])
        self.threshold = float(self.metadata.get("decision_threshold", 0.5))
        return self

    @staticmethod
    def _resolve_csv(video_path: str, metadata_csv):
        if metadata_csv:
            return Path(metadata_csv)
        guess = Path(video_path).with_suffix(".csv")     # e.g. R01.mp4 -> R01.csv
        return guess if guess.is_file() else None

    def _analyze(self, video_path, video_id=None, metadata_csv=None, **context) -> dict:
        if self.model is None:
            self.load()
        csv_path = self._resolve_csv(str(video_path), metadata_csv)
        if csv_path is None or not csv_path.is_file():
            return {"status": "skipped",
                    "error": "No timing metadata CSV supplied (pass metadata_csv=...)"}
        if not Path(str(video_path)).is_file():
            raise FileNotFoundError(f"Video not found: {video_path} (Combined model needs the video)")

        feats, n_intervals = extract_interval_features(csv_path)
        if n_intervals < MIN_INTERVALS:
            return {"status": "skipped",
                    "error": f"Only {n_intervals} frame intervals (need >= {MIN_INTERVALS})",
                    "evidence": {"n_intervals": n_intervals}}

        # Visual features come from the video file itself (notebook: extract_video_features).
        feats.update(extract_video_features(str(video_path)))

        x = pd.DataFrame([{c: feats.get(c, np.nan) for c in self.feature_columns}]) \
              .replace([np.inf, -np.inf], np.nan)
        prob = float(self.model.predict_proba(x)[:, 1][0])

        # Warn the orchestrator when the log is outside the range seen in training.
        ranges = self.metadata.get("training_feature_ranges", {})
        out_of_range = [c for c in self.feature_columns if c in ranges and np.isfinite(feats.get(c, np.nan))
                        and not (ranges[c][0] <= feats[c] <= ranges[c][1])]
        mean_ms = feats["interval_mean"]
        return {
            "fake_prob": prob,
            # confidence = how long the log is (more intervals -> steadier statistics); not P(fake)
            "confidence": float(min(1.0, n_intervals / 200.0)),
            "status": "ok",
            "evidence": {
                "binary_prediction": "FAKE" if prob >= self.threshold else "REAL",
                "decision_threshold": self.threshold,
                "n_intervals": n_intervals,
                "mean_interval_ms": float(mean_ms),
                "effective_fps": float(1000.0 / mean_ms) if mean_ms and mean_ms > 0 else None,
                "interval_std_ms": float(feats["interval_std"]),
                "interval_p95_ms": float(feats["interval_p95"]),
                "brightness_mean": _f(feats.get("brightness_mean")),
                "sharpness_mean": _f(feats.get("sharpness_mean")),
                "frame_diff_mean": _f(feats.get("frame_diff_mean")),
                "features_outside_training_range": out_of_range,
                "note": "Detects capture-pipeline cadence (virtual camera), not face manipulation.",
            },
        }


if __name__ == "__main__":
    import sys
    csv = sys.argv[2] if len(sys.argv) > 2 else None
    print(json.dumps(TimingAgent().load().analyze(sys.argv[1], metadata_csv=csv), indent=2, allow_nan=False))