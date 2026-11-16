"""
Agent 2 - rPPG / physiological forensics agent.

Feature-extraction code below (between the BEGIN/END markers) is copied VERBATIM from
"Cell 3" of agent-2-trail2-extended.ipynb. Do not edit it: the saved classifier was trained
on exactly these features, so any change silently breaks the model.
"""
from __future__ import annotations

import json
import math
import os
import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.signal import coherence

try:
    from .base import Agent          # when imported as part of the kyc_agents package
except ImportError:                  # when run directly: python rppg.py video.mp4
    from base import Agent

try:
    import mediapipe as mp
except Exception as exc:  # pragma: no cover
    mp = None
    warnings.warn(f"MediaPipe import failed: {exc}")

if hasattr(cv2, "setNumThreads"):
    cv2.setNumThreads(1)

# --------------------------------------------------------------------------------------
# Paths / constants (notebook Cells 1-2)
# --------------------------------------------------------------------------------------
MODELS_DIR = Path(__file__).resolve().parent / "models"
CLASSIFIER_PATH = MODELS_DIR / "agent2_rppg_classifier.joblib"
METADATA_PATH = MODELS_DIR / "agent2_rppg_metadata.json"
FACE_LANDMARKER_MODEL_PATH = str(MODELS_DIR / "face_landmarker.task")

CLIP_SECONDS = 8.0
MAX_SAMPLE_FPS = 30.0
MIN_SIGNAL_SECONDS = 6.0
MAX_FACE_MISSING_FRACTION = 0.20
MAX_INTERPOLATED_GAP_FRAMES = 6
FRAME_RESIZE_WIDTH = 640

MP_TASKS_AVAILABLE = bool(
    mp is not None and hasattr(mp, "tasks") and hasattr(mp.tasks, "vision")
    and hasattr(mp.tasks.vision, "FaceLandmarker")
)
MP_LEGACY_AVAILABLE = bool(
    mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
)
MP_TASKS_MODEL_READY = bool(
    MP_TASKS_AVAILABLE
    and os.path.isfile(FACE_LANDMARKER_MODEL_PATH)
    and os.path.getsize(FACE_LANDMARKER_MODEL_PATH) > 1_000_000
)
if MP_TASKS_MODEL_READY:
    ROI_EXTRACTOR = "MediaPipe Tasks FaceLandmarker"
elif MP_LEGACY_AVAILABLE:
    ROI_EXTRACTOR = "MediaPipe legacy FaceMesh"
else:
    ROI_EXTRACTOR = "OpenCV Haar-cascade fallback"

# --------------------------------------------------------------------------------------
# BEGIN verbatim notebook Cell 3
# --------------------------------------------------------------------------------------
# Cell 3 — rPPG ROI extraction, CHROM/POS/GREEN waveforms and features

# These facial landmark groups are adapted from the NFI repository's high-priority
# forehead / left-cheek / right-cheek regions. We use small patches around the landmarks,
# not the sparse image crops produced for Agent 1.
LANDMARK_REGIONS = {
    "forehead": [10, 67, 69, 104, 108, 109, 151, 299, 337, 338],
    "left_cheek": [36, 47, 50, 100, 101, 116, 117, 118, 119, 123, 126, 147, 187, 203, 205, 206, 207, 216],
    "right_cheek": [266, 280, 329, 330, 346, 347, 348, 355, 371, 411, 423, 425, 426, 427, 436],
}
REGION_NAMES = list(LANDMARK_REGIONS.keys())
METHOD_NAMES = ["green", "chrom", "pos"]


def max_true_run(mask):
    best = run = 0
    for v in mask:
        if v:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def interpolate_rgb_trace(trace, max_missing_fraction=MAX_FACE_MISSING_FRACTION, max_gap=MAX_INTERPOLATED_GAP_FRAMES):
    trace = np.asarray(trace, dtype=float)
    if trace.ndim != 2 or trace.shape[1] != 3 or len(trace) < 2:
        return None
    missing = ~np.all(np.isfinite(trace), axis=1)
    if float(missing.mean()) > max_missing_fraction or max_true_run(missing) > max_gap:
        return None
    out = trace.copy()
    x = np.arange(len(trace))
    for c in range(3):
        good = np.isfinite(out[:, c])
        if good.sum() < max(30, int(0.70 * len(trace))):
            return None
        out[:, c] = np.interp(x, x[good], out[good, c])
    return out


def landmark_region_means(frame_rgb, face_landmarks):
    h, w = frame_rgb.shape[:2]
    # Legacy FaceMesh returns an object with `.landmark`; the Tasks API returns
    # a plain list of NormalizedLandmark objects.
    lm = face_landmarks.landmark if hasattr(face_landmarks, "landmark") else face_landmarks
    # Face-width-scaled circular patches make the sampling size less resolution-dependent.
    face_width = abs(float(lm[454].x) - float(lm[234].x)) * w if len(lm) > 454 else w * 0.30
    radius = max(2, int(round(face_width * 0.022)))
    output = {}
    for region_name, indices in LANDMARK_REGIONS.items():
        mask = np.zeros((h, w), dtype=np.uint8)
        for idx in indices:
            if idx >= len(lm):
                continue
            x = int(np.clip(round(lm[idx].x * w), 0, w - 1))
            y = int(np.clip(round(lm[idx].y * h), 0, h - 1))
            cv2.circle(mask, (x, y), radius, 1, thickness=-1)
        pixels = frame_rgb[mask > 0]
        output[region_name] = pixels.mean(axis=0).astype(float) if pixels.shape[0] >= 40 else np.array([np.nan, np.nan, np.nan])
    return output


def haar_region_means(frame_rgb, cascade):
    # Fallback only: approximate skin zones within the detected face box.
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.10, minNeighbors=5, minSize=(70, 70))
    output = {name: np.array([np.nan, np.nan, np.nan], dtype=float) for name in REGION_NAMES}
    if len(boxes) == 0:
        return output
    x, y, bw, bh = max(boxes, key=lambda b: int(b[2]) * int(b[3]))
    zones = {
        "forehead": (0.25, 0.16, 0.75, 0.34),
        "left_cheek": (0.12, 0.45, 0.42, 0.70),
        "right_cheek": (0.58, 0.45, 0.88, 0.70),
    }
    for name, (x1, y1, x2, y2) in zones.items():
        xa, xb = max(0, x + int(x1 * bw)), min(frame_rgb.shape[1], x + int(x2 * bw))
        ya, yb = max(0, y + int(y1 * bh)), min(frame_rgb.shape[0], y + int(y2 * bh))
        if xb > xa and yb > ya:
            pix = frame_rgb[ya:yb, xa:xb].reshape(-1, 3)
            if len(pix) >= 40:
                output[name] = pix.mean(axis=0).astype(float)
    return output


def extract_video_rgb_traces(video_path, clip_seconds=CLIP_SECONDS):
    if not video_path or not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file is missing: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(native_fps) or native_fps < 12 or native_fps > 120 or frame_count < 2:
        cap.release()
        raise ValueError(f"Unreliable video FPS/frame count (fps={native_fps}, frames={frame_count})")

    duration = frame_count / native_fps
    actual_clip_seconds = min(float(clip_seconds), duration)
    if actual_clip_seconds < MIN_SIGNAL_SECONDS:
        cap.release()
        raise ValueError(f"Clip too short for this rPPG setup: {duration:.2f}s")

    # Use a continuous center window, reducing start/end transition bias.
    start_frame = max(0, int(round((duration - actual_clip_seconds) * 0.5 * native_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_stride = max(1, int(round(native_fps / MAX_SAMPLE_FPS)))
    effective_fps = native_fps / frame_stride

    lists = {name: [] for name in REGION_NAMES}
    background_list = []
    valid_face_count = 0
    sampled_count = 0

    cascade = None
    mesh = None
    mesh_mode = None
    try:
        if MP_TASKS_MODEL_READY:
            # Current API: MediaPipe Tasks FaceLandmarker. VIDEO mode tracks landmarks
            # across sequential frames and requires monotonically increasing timestamps.
            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=FACE_LANDMARKER_MODEL_PATH),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            mesh = mp.tasks.vision.FaceLandmarker.create_from_options(options)
            mesh_mode = "tasks"
        elif MP_LEGACY_AVAILABLE:
            # Compatibility with older environments that still expose mp.solutions.
            mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            mesh_mode = "legacy"
        else:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade.empty():
                raise RuntimeError("OpenCV Haar cascade could not be loaded.")
            mesh_mode = "haar"

        wanted_samples = int(math.ceil(actual_clip_seconds * effective_fps))
        raw_reads_needed = int(math.ceil(actual_clip_seconds * native_fps))
        for read_idx in range(raw_reads_needed):
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if read_idx % frame_stride != 0:
                continue

            h0, w0 = frame_bgr.shape[:2]
            if w0 > FRAME_RESIZE_WIDTH:
                new_h = max(1, int(round(h0 * FRAME_RESIZE_WIDTH / w0)))
                frame_bgr = cv2.resize(frame_bgr, (FRAME_RESIZE_WIDTH, new_h), interpolation=cv2.INTER_AREA)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            h, w = frame_rgb.shape[:2]

            # Background reference: mean of the top-left and top-right corner patches, as used
            # as an optional negative-control/background signal in the NFI extraction code.
            bh, bw = max(2, int(0.10 * h)), max(2, int(0.10 * w))
            bg_l = frame_rgb[:bh, :bw].reshape(-1, 3).mean(axis=0)
            bg_r = frame_rgb[:bh, w-bw:w].reshape(-1, 3).mean(axis=0)
            background_list.append(((bg_l + bg_r) / 2.0).astype(float))

            if mesh_mode == "tasks":
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                timestamp_ms = int(round((sampled_count + 1) * 1000.0 / effective_fps))
                result = mesh.detect_for_video(mp_image, timestamp_ms)
                if result.face_landmarks:
                    region_values = landmark_region_means(frame_rgb, result.face_landmarks[0])
                else:
                    region_values = {name: np.array([np.nan, np.nan, np.nan], dtype=float) for name in REGION_NAMES}
            elif mesh_mode == "legacy":
                result = mesh.process(frame_rgb)
                if result.multi_face_landmarks:
                    region_values = landmark_region_means(frame_rgb, result.multi_face_landmarks[0])
                else:
                    region_values = {name: np.array([np.nan, np.nan, np.nan], dtype=float) for name in REGION_NAMES}
            else:
                region_values = haar_region_means(frame_rgb, cascade)

            frame_good = all(np.all(np.isfinite(region_values[name])) for name in REGION_NAMES)
            valid_face_count += int(frame_good)
            sampled_count += 1
            for name in REGION_NAMES:
                lists[name].append(region_values[name])
            if sampled_count >= wanted_samples:
                break
    finally:
        cap.release()
        if mesh is not None:
            mesh.close()

    if sampled_count < int(round(MIN_SIGNAL_SECONDS * effective_fps)):
        raise ValueError(f"Too few sampled frames: {sampled_count}")
    valid_ratio = valid_face_count / max(1, sampled_count)
    traces = {}
    for region_name, values in lists.items():
        cleaned = interpolate_rgb_trace(values)
        if cleaned is None:
            raise ValueError(
                f"Insufficient continuous skin ROI for {region_name} "
                f"(valid face-frame ratio={valid_ratio:.2f})"
            )
        traces[region_name] = cleaned
    bg_trace = np.asarray(background_list, dtype=float)
    bg_clean = interpolate_rgb_trace(bg_trace, max_missing_fraction=0.01, max_gap=1)
    if bg_clean is None:
        bg_clean = bg_trace.copy()
        for c in range(3):
            good = np.isfinite(bg_clean[:, c])
            if good.sum() == 0:
                bg_clean[:, c] = 0.0
            else:
                bg_clean[:, c] = np.interp(np.arange(len(bg_clean)), np.flatnonzero(good), bg_clean[good, c])
    traces["background"] = bg_clean
    return traces, effective_fps, duration, actual_clip_seconds, valid_ratio


def rgb_to_rppg(rgb_trace, fs, method, window_seconds=1.6, overlap=0.5):
    """Windowed GREEN/CHROM/POS pulse proxy with overlap-average, following classical rPPG logic."""
    rgb_trace = np.asarray(rgb_trace, dtype=float)
    n = len(rgb_trace)
    win = max(24, int(round(window_seconds * fs)))
    step = max(1, int(round(win * (1.0 - overlap))))
    if n < win:
        return None
    starts = list(range(0, n - win + 1, step))
    if starts and starts[-1] + win < n:
        starts.append(n - win)
    if not starts:
        return None

    output = np.zeros(n, dtype=float)
    weights = np.zeros(n, dtype=float)
    eps = 1e-8
    for start in starts:
        window = rgb_trace[start:start + win]
        means = np.mean(window, axis=0)
        normalized = window / (means[None, :] + eps) - 1.0
        r, g, b = normalized[:, 0], normalized[:, 1], normalized[:, 2]

        if method == "green":
            pulse = g
        elif method == "chrom":
            x = 3.0 * r - 2.0 * g
            y = 1.5 * r + g - 1.5 * b
            alpha = np.std(x) / (np.std(y) + eps)
            pulse = x - alpha * y
        elif method == "pos":
            s1 = g - b
            s2 = g + b - 2.0 * r
            alpha = np.std(s1) / (np.std(s2) + eps)
            pulse = s1 + alpha * s2
        else:
            raise ValueError(f"Unsupported rPPG method: {method}")

        # Unit weights provide overlap averaging without suppressing clip endpoints.
        output[start:start + win] += pulse
        weights[start:start + win] += 1.0

    valid = weights > 0
    output[valid] /= weights[valid]
    if not np.all(valid):
        output[~valid] = np.interp(np.flatnonzero(~valid), np.flatnonzero(valid), output[valid])
    return output


def bandpass_bvp(x, fs, low_hz=0.70, high_hz=3.0):
    x = np.asarray(x, dtype=float)
    high = min(high_hz, fs / 2.0 - 0.25)
    if len(x) < max(60, int(fs * 4)) or high <= low_hz:
        return None
    x = x - np.mean(x)
    try:
        sos = signal.butter(3, [low_hz, high], btype="bandpass", fs=fs, output="sos")
        y = signal.sosfiltfilt(sos, x)
        if not np.all(np.isfinite(y)):
            return None
        return y
    except Exception:
        return None


SIGNAL_FEATURE_KEYS = ["mean", "std", "variance", "skewness", "kurtosis", "p2p", "zero_crossing_rate",
                       "dominant_bpm", "cardiac_band_power_ratio", "peak_power_ratio", "spectral_entropy",
                       "snr_db", "autocorr_peak"]


def signal_feature_pack(x, fs):
    # Handcrafted, interpretable signal features; dominant BPM is an estimate, not ground truth.
    y = bandpass_bvp(x, fs)
    keys = SIGNAL_FEATURE_KEYS
    if y is None or len(y) < 60 or np.std(y) < 1e-9:
        return {k: np.nan for k in keys}, None

    y_z = (y - np.mean(y)) / (np.std(y) + 1e-8)
    freqs, psd = signal.welch(y, fs=fs, nperseg=min(256, len(y)), scaling="density")
    cardiac_mask = (freqs >= 0.70) & (freqs <= min(3.0, fs / 2 - 0.25))
    total_mask = (freqs >= 0.10) & (freqs <= min(6.0, fs / 2 - 0.25))
    if not np.any(cardiac_mask):
        return {k: np.nan for k in keys}, y

    cardiac_freqs = freqs[cardiac_mask]
    cardiac_power = psd[cardiac_mask]
    peak_idx = int(np.argmax(cardiac_power))
    peak_hz = float(cardiac_freqs[peak_idx])
    peak_bpm = peak_hz * 60.0
    total_power = float(np.sum(psd[total_mask])) + 1e-12
    inband_power = float(np.sum(cardiac_power))
    peak_power_ratio = float(np.max(cardiac_power) / (inband_power + 1e-12))
    band_ratio = float(inband_power / total_power)

    # SNR around the dominant frequency and its first harmonic, with a small frequency tolerance.
    signal_mask = (np.abs(freqs - peak_hz) <= 0.15) | (np.abs(freqs - 2.0 * peak_hz) <= 0.15)
    signal_power = float(np.sum(psd[signal_mask & total_mask]))
    noise_power = float(np.sum(psd[total_mask & ~signal_mask])) + 1e-12
    snr_db = float(10.0 * np.log10((signal_power + 1e-12) / noise_power))

    p_norm = cardiac_power / (np.sum(cardiac_power) + 1e-12)
    spectral_entropy = float(-np.sum(p_norm * np.log2(p_norm + 1e-12)) / (np.log2(max(2, len(p_norm)))))

    ac = np.correlate(y_z, y_z, mode="full")[len(y_z)-1:]
    ac = ac / (ac[0] + 1e-12)
    lag_low = max(1, int(round(fs * 60.0 / 180.0)))
    lag_high = min(len(ac) - 1, int(round(fs * 60.0 / 42.0)))
    autocorr_peak = float(np.max(ac[lag_low:lag_high+1])) if lag_high > lag_low else np.nan

    feats = {
        "mean": float(np.mean(y)),
        "std": float(np.std(y)),
        "variance": float(np.var(y)),
        "skewness": float(stats.skew(y_z, bias=False)) if len(y_z) > 3 else np.nan,
        "kurtosis": float(stats.kurtosis(y_z, bias=False)) if len(y_z) > 3 else np.nan,
        "p2p": float(np.ptp(y)),
        "zero_crossing_rate": float(np.mean(np.diff(np.signbit(y_z)) != 0)),
        "dominant_bpm": float(peak_bpm),
        "cardiac_band_power_ratio": band_ratio,
        "peak_power_ratio": peak_power_ratio,
        "spectral_entropy": spectral_entropy,
        "snr_db": snr_db,
        "autocorr_peak": autocorr_peak,
    }
    return feats, y


def safe_corr(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if len(a) != len(b) or len(a) < 20 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return np.nan
    value = np.corrcoef(a, b)[0, 1]
    return float(value) if np.isfinite(value) else np.nan


def coherence_mean(a, b, fs):
    if a is None or b is None or len(a) != len(b) or len(a) < 60:
        return np.nan
    try:
        freqs, coh = coherence(a, b, fs=fs, nperseg=min(128, len(a)))
        mask = (freqs >= 0.70) & (freqs <= min(3.0, fs / 2 - 0.25))
        return float(np.mean(coh[mask])) if np.any(mask) else np.nan
    except Exception:
        return np.nan


def make_feature_record(video_path):
    traces, fs, duration, clip_seconds, valid_ratio = extract_video_rgb_traces(video_path)
    features = {}
    filtered_signals = defaultdict(dict)
    bpm_values = []
    snr_values = []
    band_ratios = []

    for region in REGION_NAMES:
        rgb = traces[region]
        for method in METHOD_NAMES:
            bvp = rgb_to_rppg(rgb, fs, method)
            pack, filtered = signal_feature_pack(bvp, fs) if bvp is not None else ({k: np.nan for k in SIGNAL_FEATURE_KEYS}, None)
            for feature_name, value in pack.items():
                features[f"feat_{region}_{method}_{feature_name}"] = value
            filtered_signals[method][region] = filtered
            if np.isfinite(pack.get("dominant_bpm", np.nan)):
                bpm_values.append(float(pack["dominant_bpm"]))
            if np.isfinite(pack.get("snr_db", np.nan)):
                snr_values.append(float(pack["snr_db"]))
            if np.isfinite(pack.get("cardiac_band_power_ratio", np.nan)):
                band_ratios.append(float(pack["cardiac_band_power_ratio"]))

    # Cross-region relationships are first-class Agent 2 evidence (inspired by NFI's spatial-coherence features).
    from itertools import combinations
    for method in ["chrom", "pos"]:
        corr_values, coh_values, region_bpm = [], [], []
        for r1, r2 in combinations(REGION_NAMES, 2):
            a, b = filtered_signals[method].get(r1), filtered_signals[method].get(r2)
            corr_values.append(safe_corr(a, b) if a is not None and b is not None else np.nan)
            coh_values.append(coherence_mean(a, b, fs))
            f1 = features.get(f"feat_{r1}_{method}_dominant_bpm", np.nan)
            f2 = features.get(f"feat_{r2}_{method}_dominant_bpm", np.nan)
            if np.isfinite(f1): region_bpm.append(float(f1))
            if np.isfinite(f2): region_bpm.append(float(f2))
        features[f"feat_cross_{method}_region_corr_mean"] = float(np.nanmean(corr_values)) if np.isfinite(corr_values).any() else np.nan
        features[f"feat_cross_{method}_region_coherence_mean"] = float(np.nanmean(coh_values)) if np.isfinite(coh_values).any() else np.nan
        features[f"feat_cross_{method}_region_coherence_std"] = float(np.nanstd(coh_values)) if np.isfinite(coh_values).any() else np.nan
        features[f"feat_cross_{method}_region_hr_std"] = float(np.nanstd(region_bpm)) if len(region_bpm) > 1 else np.nan

    # Background is kept as a diagnostic/negative control, not a classifier input (to avoid
    # accidentally turning Agent 2 into a capture-stream detector reserved for Agent 3).
    bg = traces["background"]
    bg_green = bg[:, 1] / (np.mean(bg[:, 1]) + 1e-8) - 1.0
    bg_filtered = bandpass_bvp(bg_green, fs)
    face_bg_corrs = []
    for region in REGION_NAMES:
        face_green = traces[region][:, 1] / (np.mean(traces[region][:, 1]) + 1e-8) - 1.0
        fg = bandpass_bvp(face_green, fs)
        if fg is not None and bg_filtered is not None:
            face_bg_corrs.append(safe_corr(fg, bg_filtered))
    bg_face_corr = float(np.nanmean(face_bg_corrs)) if np.isfinite(face_bg_corrs).any() else np.nan

    mean_band_ratio = float(np.mean(band_ratios)) if band_ratios else 0.0
    mean_snr = float(np.mean(snr_values)) if snr_values else -10.0
    mean_cross_coh = np.nanmean([
        features.get("feat_cross_chrom_region_coherence_mean", np.nan),
        features.get("feat_cross_pos_region_coherence_mean", np.nan),
    ])
    mean_cross_coh = float(mean_cross_coh) if np.isfinite(mean_cross_coh) else 0.0
    snr_quality = float(1.0 / (1.0 + np.exp(-np.clip((mean_snr + 5.0) / 6.0, -30, 30))))
    quality_score = float(np.clip(valid_ratio * (0.45 * np.clip(mean_band_ratio, 0, 1) + 0.30 * snr_quality + 0.25 * np.clip(mean_cross_coh, 0, 1)), 0, 1))

    record = {
        "clip_fps": float(fs),
        "source_duration_seconds": float(duration),
        "processed_clip_seconds": float(clip_seconds),
        "valid_face_frame_ratio": float(valid_ratio),
        "rppg_signal_quality_score": quality_score,
        "rppg_dominant_bpm_estimate": float(np.median(bpm_values)) if bpm_values else np.nan,
        "rppg_bpm_region_dispersion": float(np.std(bpm_values)) if len(bpm_values) > 1 else np.nan,
        "rppg_cross_region_coherence": mean_cross_coh,
        "diagnostic_face_background_correlation": bg_face_corr,
        **features,
    }
    return record

# --------------------------------------------------------------------------------------
# END verbatim notebook Cell 3
# --------------------------------------------------------------------------------------


def _finite_or_none(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


class RPPGAgent(Agent):
    """Agent 2: rPPG-based deepfake evidence. Output follows the shared agent schema."""

    name = "rppg"
    MIN_VALID_FRAME_RATIO = 0.70   # notebook Cell 9
    LOW_QUALITY = 0.15             # notebook Cell 9

    def __init__(self, models_dir: Path | str | None = None):
        self.models_dir = Path(models_dir) if models_dir else MODELS_DIR
        self.model = None
        self.feature_columns = None
        self.threshold = None
        self.metadata = None

    def load(self) -> "RPPGAgent":
        self.model = joblib.load(self.models_dir / "agent2_rppg_classifier.joblib")
        with open(self.models_dir / "agent2_rppg_metadata.json", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.feature_columns = list(self.metadata["feature_columns"])
        self.threshold = float(self.metadata["decision_threshold"])
        trained_backend = self.metadata.get("face_roi_backend")
        if trained_backend and trained_backend != ROI_EXTRACTOR:
            warnings.warn(
                f"ROI backend mismatch: model trained with '{trained_backend}' but this "
                f"environment uses '{ROI_EXTRACTOR}'. Scores may be unreliable. Put "
                "face_landmarker.task in models/ and install mediapipe==0.10.35."
            )
        return self

    def _analyze(self, video_path, video_id: str | None = None, **context) -> dict:
        if self.model is None:
            self.load()
        result = {
            "fake_prob": None,
            "confidence": None,
            "status": "error",
            "evidence": {},
        }
        try:
            record = make_feature_record(str(video_path))
            x = pd.DataFrame(
                [{c: record.get(c, np.nan) for c in self.feature_columns}]
            ).replace([np.inf, -np.inf], np.nan)
            prob = float(self.model.predict_proba(x)[:, 1][0])
            quality = _finite_or_none(record.get("rppg_signal_quality_score"))
            valid_ratio = _finite_or_none(record.get("valid_face_frame_ratio"))
            available = bool(
                quality is not None and valid_ratio is not None
                and valid_ratio >= self.MIN_VALID_FRAME_RATIO
            )
            if not available:
                evidence_status = "low_or_unavailable_signal"
            elif quality < self.LOW_QUALITY:
                evidence_status = "low_signal_quality"
            else:
                evidence_status = "signal_extracted"

            result.update({
                # Always report the raw probability, but the orchestrator must only use it
                # when status == "ok".
                "fake_prob": prob,
                "confidence": quality,
                "status": "ok" if available else "skipped",
                "evidence": {
                    "binary_prediction": "FAKE" if prob >= self.threshold else "REAL",
                    "decision_threshold": self.threshold,
                    "signal_quality": quality,
                    "valid_face_frame_ratio": valid_ratio,
                    "dominant_bpm_estimate": _finite_or_none(record.get("rppg_dominant_bpm_estimate")),
                    "bpm_region_dispersion": _finite_or_none(record.get("rppg_bpm_region_dispersion")),
                    "cross_region_coherence": _finite_or_none(record.get("rppg_cross_region_coherence")),
                    "face_background_correlation": _finite_or_none(record.get("diagnostic_face_background_correlation")),
                    "evidence_status": evidence_status,
                    "note": "Classifier output is evidence, not proof; weigh with signal quality and other agents.",
                },
            })
        except Exception as exc:
            result["status"] = "skipped"   # extraction failed (no face / clip too short / unreadable)
            result["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        return result


if __name__ == "__main__":
    import sys
    agent = RPPGAgent().load()
    print(json.dumps(agent.analyze(sys.argv[1]), indent=2, allow_nan=False))