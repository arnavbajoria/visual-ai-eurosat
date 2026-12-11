"""
hybrid_sweep.py  -  How does the hybrid weight w change a greedy nearest-neighbour walk?

The hybrid similarity is  w * colour + (1 - w) * CLIP  (both z-scored first; see grid_generator.similarity),
so w = 0 is CLIP only and w = 1 is colour histogram (hist_concat) only.

Design (planned with Arnav, 11 Dec 2026):
  - 3 seeds; each seed picks its own 400-tile stratified subset (40 tiles per class);
  - 10 start tiles per seed: one random tile from each class (chosen with the same seed);
  - for each w in 0, 0.25, 0.5, 0.75, 1: run the greedy walk from each start tile (30 walks per w).
For every walk we measure, over its 399 steps:
  same_class   share of steps that stay in the same class
  clip_smooth  average CLIP cosine between consecutive tiles
  colour_smooth average colour-histogram cosine between consecutive tiles
Baseline: a random order of the same subset. Its expected values are exact, not simulated:
  same-class   = sum over classes n_c (n_c - 1) / (n (n - 1))      (= 39/399 for 40 per class)
  smoothness   = average similarity over all pairs of different tiles in the subset
Check: the walk from ES21560 on seed 0 must reproduce grid_generator's own sweep.

Run:  python hybrid_sweep.py
Writes outputs/analysis/hybrid_sweep_walks.csv (one row per walk), hybrid_sweep_summary.csv,
hybrid_sweep_baseline.csv and hybrid_sweep.png.
"""

import numpy as np
import pandas as pd

from config import CLASSES, OUTPUT_DIR
import grid_generator as gg

WEIGHTS = [0, 0.25, 0.5, 0.75, 1]
SEEDS = [0, 1, 2]
N_TILES = 400
REFERENCE_START = "ES21560"            # the start tile of the earlier one-tile sweep
OUT_DIR = OUTPUT_DIR / "analysis"


def start_tiles(subset, seed):
    """One random tile per class from the subset, in class order (seeded)."""
    labels = gg._meta()["class_idx"].to_numpy()
    rng = np.random.default_rng(seed)
    return [int(rng.choice(subset[labels[subset] == c])) for c in range(len(CLASSES))]


def walk_scores(order):
    """Same-class share and CLIP / colour smoothness of one ordering."""
    labels = gg._meta()["class_idx"].to_numpy()
    return {"same_class": float((labels[order[1:]] == labels[order[:-1]]).mean()),
            "clip_smooth": gg.step_similarity(order, "clip"),
            "colour_smooth": gg.step_similarity(order, gg.HYBRID_HIST)}


def random_baseline(subset):
    """Exact expected scores of a random order of `subset` (average over all pairs of different tiles)."""
    labels = gg._meta()["class_idx"].to_numpy()[subset]
    n = len(subset)
    counts = np.bincount(labels)
    result = {"same_class": float((counts * (counts - 1)).sum() / (n * (n - 1)))}
    for key, feature in [("clip_smooth", "clip"), ("colour_smooth", gg.HYBRID_HIST)]:
        f = gg._features(feature)[subset].astype(np.float64)
        s = f @ f.T
        result[key] = float((s.sum() - np.trace(s)) / (n * (n - 1)))
    return result


def run_sweep(seeds=SEEDS, weights=WEIGHTS, n=N_TILES):
    """Return (walks, baseline): one row per walk, and one baseline row per seed."""
    meta = gg._meta()
    walks, baseline = [], []
    for seed in seeds:
        subset = gg.select_subset(n, "stratified", seed)
        baseline.append({"seed": seed, **random_baseline(subset)})
        for start in start_tiles(subset, seed):
            for w in weights:
                order = gg.order_greedy_walk(subset, start, "hybrid", w)
                walks.append({"seed": seed, "start_id": meta.loc[start, "id"],
                              "start_class": meta.loc[start, "class"], "w": w, **walk_scores(order)})
    return pd.DataFrame(walks), pd.DataFrame(baseline)


def summarise(walks):
    """Mean and standard deviation over all walks per w, plus each seed's mean (same-class share)."""
    metrics = ["same_class", "clip_smooth", "colour_smooth"]
    summary = walks.groupby("w")[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    per_seed = walks.groupby(["w", "seed"])["same_class"].mean().unstack()
    per_seed.columns = [f"same_class_seed{s}" for s in per_seed.columns]
    summary["walks"] = walks.groupby("w").size()
    return summary.join(per_seed).reset_index()


def reference_walks(weights=WEIGHTS, n=N_TILES):
    """The earlier one-tile sweep: start ES21560, seed-0 subset (for checking)."""
    meta = gg._meta()
    subset = gg.select_subset(n, "stratified", 0)
    start = int(meta.index[meta["id"] == REFERENCE_START][0])
    return pd.DataFrame([{"w": w, **walk_scores(gg.order_greedy_walk(subset, start, "hybrid", w))}
                         for w in weights])


def plot(summary, baseline, path):
    """Three panels against w: mean +- standard deviation over the walks; dashed = random order."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("same_class", "Same-class steps (%)", 100),
              ("clip_smooth", "CLIP similarity per step", 1),
              ("colour_smooth", "Colour similarity per step", 1)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (key, title, scale) in zip(axes, panels):
        ax.errorbar(summary["w"], summary[f"{key}_mean"] * scale, yerr=summary[f"{key}_std"] * scale,
                    color="#2a6fbb", marker="o", markersize=5, linewidth=2, capsize=4)
        base = baseline[key].mean() * scale
        ax.axhline(base, color="#888888", linestyle="--", linewidth=1)
        ax.annotate("random order", (1, base), xytext=(-2, 4), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8, color="#555555")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("w  (0 = CLIP only, 1 = colour only)", fontsize=9)
        ax.set_xticks(WEIGHTS)
        ax.grid(axis="y", color="#e5e5e5")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Greedy walks over 400 tiles: {len(SEEDS)} subsets x 10 start tiles per w "
                 "(mean +- standard deviation)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    walks, baseline = run_sweep()
    summary = summarise(walks)
    walks.to_csv(OUT_DIR / "hybrid_sweep_walks.csv", index=False)
    summary.to_csv(OUT_DIR / "hybrid_sweep_summary.csv", index=False)
    baseline.to_csv(OUT_DIR / "hybrid_sweep_baseline.csv", index=False)
    plot(summary, baseline, OUT_DIR / "hybrid_sweep.png")

    pd.set_option("display.width", 200)
    print(f"{len(walks)} walks ({len(SEEDS)} seeds x 10 start tiles x {len(WEIGHTS)} weights)\n")
    show = summary.copy()
    for col in show.columns:
        if col.startswith("same_class"):
            show[col] = (show[col] * 100).round(1)
        elif col != "walks" and col != "w":
            show[col] = show[col].round(3)
    print("Per w (same-class in %; smoothness = mean cosine per step):")
    print(show.to_string(index=False))
    print("\nRandom order (exact expectation) per seed:")
    print(baseline.assign(same_class=lambda d: (d.same_class * 100).round(1)).round(3).to_string(index=False))
    ref = reference_walks()
    print(f"\nCheck, walk from {REFERENCE_START} (seed 0) same-class %:",
          " / ".join(f"{v:.1f}" for v in ref["same_class"] * 100))
    print(f"\nsaved {OUT_DIR}/hybrid_sweep_*.csv and hybrid_sweep.png")


if __name__ == "__main__":
    main()
