"""
tests/test_sweep.py  -  checks that hybrid_sweep.py measures what it claims.

Needs the cached features (run extract_features.py first).
Run from the project folder:   python tests/test_sweep.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the project folder

import numpy as np

import grid_generator as gg
import hybrid_sweep as hs


def test_reference_walk_reproduces_the_earlier_sweep():
    """Start ES21560 on the seed-0 subset gives the post-QuickGELU one-tile sweep (same-class %)."""
    got = (hs.reference_walks()["same_class"] * 100).round(1).tolist()
    assert got == [66.4, 65.7, 64.4, 57.6, 46.9], got


def test_one_start_tile_per_class_inside_the_subset():
    labels = gg._meta()["class_idx"].to_numpy()
    for seed in hs.SEEDS:
        subset = gg.select_subset(hs.N_TILES, "stratified", seed)
        starts = hs.start_tiles(subset, seed)
        assert set(starts) <= set(subset.tolist())
        assert sorted(labels[starts].tolist()) == list(range(10))


def test_random_baseline_is_exact():
    """Same-class = 39/399 for 40 tiles per class; smoothness = mean over pairs of different tiles
    (compared with a slow loop over every pair)."""
    subset = gg.select_subset(60, "stratified", 0)            # small: the loop is slow
    base = hs.random_baseline(subset)
    assert abs(base["same_class"] - 6 * 5 * 10 / (60 * 59)) < 1e-12
    f = gg._features("clip")[subset].astype(np.float64)
    pairs = [f[i] @ f[j] for i in range(60) for j in range(60) if i != j]
    assert abs(base["clip_smooth"] - np.mean(pairs)) < 1e-9


def test_end_weights_are_the_single_features():
    """w = 0 walks exactly like CLIP alone and w = 1 exactly like the colour histogram alone."""
    subset = gg.select_subset(200, "stratified", 1)
    start = int(subset[0])
    assert np.array_equal(gg.order_greedy_walk(subset, start, "hybrid", 0),
                          gg.order_greedy_walk(subset, start, "clip"))
    assert np.array_equal(gg.order_greedy_walk(subset, start, "hybrid", 1),
                          gg.order_greedy_walk(subset, start, gg.HYBRID_HIST))


def test_sweep_shape():
    walks, baseline = hs.run_sweep(seeds=[0], weights=[0, 1], n=100)
    assert len(walks) == 10 * 2 and len(baseline) == 1
    assert walks[["same_class", "clip_smooth", "colour_smooth"]].notna().all().all()
    summary = hs.summarise(walks)
    assert summary["walks"].tolist() == [10, 10]


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for t in tests:
        start = time.time()
        t()
        print(f"PASS  {t.__name__}  ({time.time() - start:.1f} s)")
    print(f"All {len(tests)} tests passed.")
