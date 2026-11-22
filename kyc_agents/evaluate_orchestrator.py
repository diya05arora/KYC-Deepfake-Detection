"""
Evaluate the orchestrator (binary REAL / FAKE) on a test set of videos with optional timing CSVs.

Typical use: ONE folder containing the test mp4 files and their CSVs
  python evaluate_orchestrator.py --test-dir D:/test_set --out-dir eval_out

  * Each video is paired with the CSV that has the SAME file name (stem), looked up next to the
    video, then anywhere under --csv-dir (if given), then anywhere under --test-dir. Videos without
    a CSV (e.g. FF++ clips) simply run without the capture-integrity agent.
  * Ground-truth labels (REAL/FAKE), first match wins:
      1. --labels CSV with columns `video,label` (video = file name or path; label = real/fake/0/1)
      2. a folder name in the path: real/original*/genuine/physical -> REAL;
         fake/manipulated*/Deepfakes/Face2Face/FaceSwap/NeuralTextures/FaceShifter/
         DeepFakeDetection/virtual/injected -> FAKE
      3. the file name: contains "real" -> REAL; contains fake/virtual/inject/obs/manycam/snap -> FAKE
    If a label cannot be inferred the script stops and tells you which file.

Other inputs (still supported): --ffpp-dir / --ffpp-manifest and --agent3-videos /
--agent3-metadata / --agent3-labels for the two datasets separately (reported separately too).

Agent outputs are cached in <out-dir>/agent_cache.jsonl, so interrupted runs resume and fusion
settings can be re-tuned instantly (--config-json). --tune-weights grid-searches the agent
weights on THIS data: only do that on a validation set, then test on a different set.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from orchestrator import AGENTS, Orchestrator, OrchestratorConfig, fuse  # noqa: E402

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
FAKE_PARTS = {"manipulated_sequences", "deepfakes", "face2face", "faceswap", "neuraltextures",
              "faceshifter", "deepfakedetection", "fake", "fakes", "virtual", "injected"}
REAL_PARTS = {"original_sequences", "original", "real", "reals", "genuine", "physical", "youtube", "actors"}
FAKE_WORDS = ("fake", "virtual", "inject", "obs", "manycam", "snap", "unity", "xsplit", "deepfake")


# ------------------------------------------------------------------------------------------
# dataset discovery
# ------------------------------------------------------------------------------------------
def _videos(root: Path):
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT)


def _norm_label(v) -> str:
    v = str(v).strip().lower()
    if v in ("real", "0", "genuine", "physical", "live", "bonafide", "original"):
        return "REAL"
    if v in ("fake", "1", "virtual", "injected", "spoof", "deepfake", "manipulated"):
        return "FAKE"
    raise ValueError(f"Unrecognised label: {v!r}")


def _read_labels(path: Path, base: Path | None):
    """Returns {resolved path: label} and {file name lower: label} lookups."""
    by_path, by_name = {}, {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {k.strip().lower(): v for k, v in row.items()}
            vp = Path(row["video"])
            lab = _norm_label(row["label"])
            by_name[vp.name.lower()] = lab
            if base is not None and not vp.is_absolute():
                vp = base / vp
            by_path[vp.resolve()] = lab
    return by_path, by_name


def infer_label(vp: Path, root: Path | None, labels=None, strict_name=True):
    if labels:
        by_path, by_name = labels
        if vp.resolve() in by_path:
            return by_path[vp.resolve()]
        if vp.name.lower() in by_name:
            return by_name[vp.name.lower()]
    parts = {p.lower() for p in (vp.relative_to(root).parts[:-1] if root else vp.parts[:-1])}
    if root:
        parts.add(root.name.lower())
    # exact names (original_sequences, Deepfakes, ...) or any folder name containing real/fake,
    # e.g. video_real / video_fake
    fake = bool(parts & FAKE_PARTS) or any("fake" in p for p in parts)
    real = bool(parts & REAL_PARTS) or any("real" in p for p in parts)
    if fake and not real:
        return "FAKE"
    if real and not fake:
        return "REAL"
    name = vp.stem.lower()
    if "real" in name and not any(w in name for w in FAKE_WORDS):
        return "REAL"
    if any(w in name for w in FAKE_WORDS):
        return "FAKE"
    raise SystemExit(f"Cannot infer the label of {vp}. Pass --labels with columns video,label.")


def _csv_index(*roots):
    idx = {}
    for r in roots:
        if r and Path(r).is_dir():
            for p in sorted(Path(r).rglob("*.csv")):
                if p not in idx.setdefault(p.stem.lower(), []):
                    idx[p.stem.lower()].append(p)
    return idx


def _pick_csv(cands, label):
    """Several CSVs may share a stem (e.g. csv_real/R01.csv and csv_fake/R01.csv): take the one
    whose folder path agrees with the video's label."""
    if not cands:
        return None
    word = "real" if label == "REAL" else "fake"
    other = "fake" if label == "REAL" else "real"
    for p in cands:
        low = "/".join(p.parts).lower()
        if word in low and other not in low:
            return p
    return cands[0]


def build_items(args):
    items = []
    labels = _read_labels(Path(args.labels), Path(args.test_dir) if args.test_dir else None) if args.labels else None

    if args.test_dir:
        root = Path(args.test_dir)
        idx_extra = _csv_index(args.csv_dir, root)
        if args.video_dirs:
            vids = []
            for d in args.video_dirs:
                d = Path(d) if Path(d).is_absolute() else root / d
                if not d.is_dir():
                    raise SystemExit(f"--video-dirs folder not found: {d}")
                vids += _videos(d)
            vids = sorted(set(vids))
        else:
            vids = _videos(root)
        for vp in vids:
            label = infer_label(vp, root, labels)
            sibling = vp.with_suffix(".csv")
            csv_path = sibling if sibling.is_file() else _pick_csv(idx_extra.get(vp.stem.lower()), label)
            items.append(dict(dataset="test", video=vp, csv=csv_path, label=label))

    if args.ffpp_manifest or args.ffpp_dir:
        if args.ffpp_manifest:
            by_path, _ = _read_labels(Path(args.ffpp_manifest), Path(args.ffpp_dir) if args.ffpp_dir else None)
            items += [dict(dataset="ffpp", video=vp, csv=None, label=lab) for vp, lab in by_path.items()]
        else:
            root = Path(args.ffpp_dir)
            items += [dict(dataset="ffpp", video=vp, csv=None, label=infer_label(vp, root))
                      for vp in _videos(root)]

    if args.agent3_videos:
        vroot = Path(args.agent3_videos)
        meta = _csv_index(args.agent3_metadata)
        a3 = _read_labels(Path(args.agent3_labels), vroot) if args.agent3_labels else None
        for vp in _videos(vroot):
            label = infer_label(vp, vroot, a3)
            items.append(dict(dataset="agent3", video=vp, csv=_pick_csv(meta.get(vp.stem.lower()), label),
                              label=label))
    return items


def subsample(items, per_class, seed):
    if not per_class:
        return items
    rng, out = random.Random(seed), []
    for ds in sorted({i["dataset"] for i in items}):
        for lab in ("REAL", "FAKE"):
            pool = [i for i in items if i["dataset"] == ds and i["label"] == lab]
            rng.shuffle(pool)
            out += pool[:per_class]
    return out


# ------------------------------------------------------------------------------------------
# metrics
# ------------------------------------------------------------------------------------------
def _div(a, b):
    return a / b if b else None


def _fmt(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def metrics(rows):
    n = len(rows)
    if n == 0:
        return {}
    pos = [r for r in rows if r["label"] == "FAKE"]
    neg = [r for r in rows if r["label"] == "REAL"]
    tp = sum(r["verdict"] == "FAKE" for r in pos)
    tn = sum(r["verdict"] == "REAL" for r in neg)
    fp, fn = len(neg) - tn, len(pos) - tp
    recall, spec = _div(tp, len(pos)), _div(tn, len(neg))
    m = {
        "n": n, "n_real": len(neg), "n_fake": len(pos),
        "accuracy": _div(tp + tn, n),
        "balanced_accuracy": None if recall is None or spec is None else (recall + spec) / 2,
        "fake_recall": recall, "real_specificity": spec,
        "fake_precision": _div(tp, tp + fp),
        "f1_fake": _div(2 * tp, 2 * tp + fp + fn),
        "confusion": {"TP": tp, "FN": fn, "TN": tn, "FP": fp},
    }
    for a in AGENTS:
        ok = [r for r in rows if r.get(f"{a}_status") == "ok"]
        m[f"coverage_{a}"] = _div(len(ok), n)
        m[f"standalone_accuracy_{a}"] = _div(sum(r[f"{a}_pred"] == r["label"] for r in ok), len(ok))
        shares = [r[f"share_{a}"] for r in rows if r.get(f"share_{a}") is not None]
        m[f"mean_weight_share_{a}"] = sum(shares) / len(shares) if shares else 0.0
    return m


def injection_metrics(rows):
    """Treats label FAKE as 'virtual camera'. Only valid for sets where FAKE means injected."""
    a = [r for r in rows if r["virtually_injected"] is not None]
    if not a:
        return {}
    fk, rl = [r for r in a if r["label"] == "FAKE"], [r for r in a if r["label"] == "REAL"]
    tpr = _div(sum(r["virtually_injected"] for r in fk), len(fk))
    tnr = _div(sum(not r["virtually_injected"] for r in rl), len(rl))
    return {"n_assessed": len(a), "flagged_injected_rate_on_fake": tpr, "not_flagged_rate_on_real": tnr,
            "flag_balanced_accuracy": None if tpr is None or tnr is None else (tpr + tnr) / 2}


def print_report(name, m, inj=None):
    if not m:
        return
    c = m["confusion"]
    print(f"\n=== {name}  (n={m['n']}: {m['n_real']} real / {m['n_fake']} fake) ===")
    print(f"  FINAL ACCURACY (orchestrator)     : {_fmt(m['accuracy'])}")
    print(f"  Balanced accuracy / F1 (fake)     : {_fmt(m['balanced_accuracy'])} / {_fmt(m['f1_fake'])}")
    print(f"  Fake recall / real specificity    : {_fmt(m['fake_recall'])} / {_fmt(m['real_specificity'])}"
          f"   (fake precision {_fmt(m['fake_precision'])})")
    print(f"  Confusion  TP={c['TP']} FN={c['FN']} TN={c['TN']} FP={c['FP']}")
    for a in AGENTS:
        print(f"  {a:18s} ran on {_fmt(m[f'coverage_{a}']):>6}   alone: {_fmt(m[f'standalone_accuracy_{a}']):>6}"
              f"   avg decision share {_fmt(m[f'mean_weight_share_{a}'])}")
    if inj:
        print(f"  Injection flag (label FAKE == virtual): flagged {_fmt(inj['flagged_injected_rate_on_fake'])} of FAKE, "
              f"not flagged {_fmt(inj['not_flagged_rate_on_real'])} of REAL (n={inj['n_assessed']})")


# ------------------------------------------------------------------------------------------
def tune_weights(items, cache, cfg, step=0.05):
    """Grid-search agent weights (sum=1) for best balanced accuracy; ties -> closest to current."""
    best = None
    steps = int(round(1 / step))
    for i, j in itertools.product(range(steps + 1), repeat=2):
        if i + j > steps:
            continue
        w = {"visual": i * step, "rppg": j * step, "capture_integrity": (steps - i - j) * step}
        c = OrchestratorConfig(**{**cfg.__dict__, "weights": w})
        rows = [{"label": it["label"], "verdict": fuse(cache[f"{it['dataset']}::{it['video']}"], c)["verdict"]}
                for it in items]
        m = metrics([{**r, **{f"{a}_status": None for a in AGENTS}} for r in rows])
        dist = sum(abs(w[k] - cfg.weights[k]) for k in w)
        key = (m["balanced_accuracy"] or 0, m["accuracy"] or 0, -dist)
        if best is None or key > best[0]:
            best = (key, w)
    return best[1], best[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", help="folder with test videos (and their CSVs)")
    ap.add_argument("--video-dirs", nargs="+",
                    help="only scan these sub-folders of --test-dir (e.g. video_real video_fake)")
    ap.add_argument("--csv-dir", help="extra folder to search for CSVs")
    ap.add_argument("--labels", help="CSV with columns video,label")
    ap.add_argument("--ffpp-dir")
    ap.add_argument("--ffpp-manifest")
    ap.add_argument("--agent3-videos")
    ap.add_argument("--agent3-metadata")
    ap.add_argument("--agent3-labels")
    ap.add_argument("--out-dir", default="eval_out")
    ap.add_argument("--mode", default="auto", choices=["auto", "subprocess", "inprocess"])
    ap.add_argument("--max-per-class", type=int, default=0, help="subsample N real + N fake per dataset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config-json", help="JSON of OrchestratorConfig overrides")
    ap.add_argument("--tune-weights", action="store_true",
                    help="grid-search agent weights on this data (use a validation set!)")
    args = ap.parse_args()

    items = subsample(build_items(args), args.max_per_class, args.seed)
    if not items:
        raise SystemExit("No videos found. Pass --test-dir (or --ffpp-dir / --agent3-videos).")
    print(f"{len(items)} videos ({sum(i['csv'] is not None for i in items)} with a timing CSV).")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = OrchestratorConfig()
    if args.config_json:
        for k, v in json.load(open(args.config_json)).items():
            if not hasattr(cfg, k):
                raise SystemExit(f"Unknown config field: {k}")
            setattr(cfg, k, {**getattr(cfg, k), **v} if isinstance(v, dict) else v)

    cache_path, cache = out / "agent_cache.jsonl", {}
    if cache_path.is_file():
        for line in open(cache_path, encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                cache[rec["key"]] = rec["results"]

    orch = Orchestrator(config=cfg, mode=args.mode)
    t0 = time.time()
    with open(cache_path, "a", encoding="utf-8") as cf:
        for i, it in enumerate(items, 1):
            key = f"{it['dataset']}::{it['video']}"
            if key not in cache:
                cache[key] = orch.run_agents(it["video"], metadata_csv=it["csv"], video_id=Path(it["video"]).stem)
                cf.write(json.dumps({"key": key, "results": cache[key]}, default=str, allow_nan=False) + "\n")
                cf.flush()
                print(f"[{i}/{len(items)}] {it['dataset']} {Path(it['video']).name} ({time.time() - t0:.0f}s)", flush=True)

    if args.tune_weights:
        w, key = tune_weights(items, cache, cfg)
        print(f"\nBest weights on this data: {w}  (balanced acc {_fmt(key[0])}, acc {_fmt(key[1])})")
        print("WARNING: tuned on the data it is scored on; confirm on a separate test set.")
        json.dump({"weights": w}, open(out / "tuned_weights.json", "w"), indent=2)
        print(f"Saved {out / 'tuned_weights.json'}; use it with --config-json on the real test set.")

    rows = []
    for it in items:
        res = cache[f"{it['dataset']}::{it['video']}"]
        rep = fuse(res, cfg)
        row = {"dataset": it["dataset"], "video": str(it["video"]), "csv": str(it["csv"] or ""),
               "label": it["label"], "verdict": rep["verdict"], "correct": rep["verdict"] == it["label"],
               "final_score": rep["final_score"], "virtually_injected": rep["virtually_injected"],
               "capture_risk": rep["capture_risk"], "timing_score": rep["timing_score"],
               "reasons": " | ".join(rep["reasons"])}
        for a in AGENTS:
            r = res.get(a, {})
            row[f"{a}_status"] = r.get("status")
            row[f"{a}_prob"] = r.get("fake_prob")
            row[f"{a}_pred"] = (r.get("evidence") or {}).get("binary_prediction")
            row[f"share_{a}"] = rep["weight_shares"].get(a)
            if r.get("status") != "ok" and r.get("error"):
                row[f"{a}_error"] = str(r["error"])[:200]
        rows.append(row)

    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("dataset", "video", "label", "verdict", "correct"), k))
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary = {"config": cfg.__dict__}
    names = ["overall"] + sorted({r["dataset"] for r in rows})
    for name in names:
        subset = rows if name == "overall" else [r for r in rows if r["dataset"] == name]
        m = metrics(subset)
        inj = injection_metrics(subset) if name in ("agent3", "test") else None
        summary[name] = {**m, **({"injection": inj} if inj else {})}
        print_report(name, m, inj)
    json.dump(summary, open(out / "summary.json", "w"), indent=2, default=str)
    print(f"\nWrote {out / 'results.csv'} and {out / 'summary.json'}")


if __name__ == "__main__":
    main()
