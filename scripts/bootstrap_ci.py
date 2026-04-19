"""
Compute 95% bootstrap confidence intervals using PRE-COMPUTED per-sample
metrics saved in results.csv (columns: Filename, Prediction, GroundTruth,
BLEU, ROUGE1, METEOR, BERT_F1).

Reading pre-computed metrics is:
  - Fast (no model loading)
  - Guaranteed consistent with the benchmark's metrics_report.json

Modes:
  single         : exactly one dir
  pooled         : concat per-sample rows across dirs (useful for "all baselines
                   under one method")
  per_seed_mean  : for each sample name, average its per-sample metric across
                   seeds; then bootstrap over samples

Usage:
  python scripts/bootstrap_ci.py --dirs output/abshene_direct --n_boot 1000
  python scripts/bootstrap_ci.py \
      --dirs "output/abshene_winner_seeds/infer_r8*" \
      --mode per_seed_mean --n_boot 1000
"""

import argparse
import csv
import glob
import os

import numpy as np


METRIC_COLS = {
    "bleu": "BLEU",
    "rouge1": "ROUGE1",
    "meteor": "METEOR",
    "bert_f1": "BERT_F1",
}


def load_results_csv(d: str):
    """Load per-sample metrics from results.csv. Returns dict name->{metric: value}."""
    path = os.path.join(d, "results.csv")
    if not os.path.exists(path):
        return None
    out = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("Filename", "").strip()
            if not name:
                continue
            vals = {}
            for k_out, k_csv in METRIC_COLS.items():
                v = row.get(k_csv, "")
                try:
                    vals[k_out] = float(v)
                except (ValueError, TypeError):
                    vals[k_out] = 0.0
            out[name] = vals
    return out


def bootstrap(values: list, n_boot: int, seed: int = 42):
    """Return (point, lo_95, hi_95) from bootstrap."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        means[b] = v[idx].mean()
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--mode", choices=["single", "pooled", "per_seed_mean"], default="single")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Resolve globs
    dirs = []
    for d in args.dirs:
        matches = sorted(glob.glob(d))
        if matches:
            dirs.extend([m for m in matches if os.path.isdir(m)])
        elif os.path.isdir(d):
            dirs.append(d)
    if not dirs:
        raise SystemExit(f"No valid dirs found in {args.dirs}")
    print(f"Loaded dirs: {dirs}")

    # Load all dirs
    loaded = []
    for d in dirs:
        r = load_results_csv(d)
        if r is None:
            print(f"[warn] no results.csv in {d}")
            continue
        loaded.append((d, r))
    if not loaded:
        raise SystemExit("No dirs with results.csv.")

    if args.mode == "single":
        assert len(loaded) == 1
        name_map = loaded[0][1]
        per = {m: [name_map[n][m] for n in name_map] for m in METRIC_COLS}
    elif args.mode == "pooled":
        per = {m: [] for m in METRIC_COLS}
        for _, name_map in loaded:
            for _, vals in name_map.items():
                for m in METRIC_COLS:
                    per[m].append(vals[m])
    else:  # per_seed_mean
        common = sorted(set.intersection(*[set(nm.keys()) for _, nm in loaded]))
        if not common:
            raise SystemExit("No overlapping sample names across dirs.")
        print(f"Overlapping samples: {len(common)}")
        per = {m: [] for m in METRIC_COLS}
        for n in common:
            for m in METRIC_COLS:
                vals = [nm[n][m] for _, nm in loaded]
                per[m].append(sum(vals) / len(vals))

    n = len(per["bleu"])
    print(f"Samples: {n}  |  Bootstrap resamples: {args.n_boot}")
    print("\n==== 95% Bootstrap CI ====")
    for m in ("bleu", "rouge1", "meteor", "bert_f1"):
        pt, lo, hi = bootstrap(per[m], args.n_boot, args.seed)
        print(f"{m:<10}: {pt:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
