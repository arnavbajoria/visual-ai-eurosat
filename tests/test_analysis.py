"""
tests/test_analysis.py  -  checks that visual_analysis.py computes what it claims.

Needs the real cached features (run extract_features.py first).
Run from the project folder:   python tests/test_analysis.py
(Each test is a plain function with asserts, so pytest can also run it if installed.)
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the project folder

import numpy as np

import extract_features as ef
import visual_analysis as va

META = ef.load_metadata()
LABELS = META["class_idx"].to_numpy()
QUERIES = np.random.default_rng(0).choice(len(META), size=1000, replace=False)  # as quality_check


def test_matches_part2_bruteforce():
    """Chunked top-k finds the same neighbours and scores as the Part 2 quality-check code."""
    expected = {"clip": 0.839, "avg_rgb": 0.516, "hist_joint": 0.642}  # printed by extract_features.py
    for name, score in expected.items():
        feats = ef.load_feature(name)
        nbrs = va.top_k_neighbours(feats, ef.FEATURES[name]["metric"])
        sims = ef.similarity_to(name, feats, QUERIES)
        sims[np.arange(len(QUERIES)), QUERIES] = -np.inf
        brute = np.argpartition(-sims, 10, axis=1)[:, :10]
        same_sets = np.mean([set(a) == set(b) for a, b in zip(nbrs[QUERIES], brute)])
        new = (LABELS[nbrs[QUERIES]] == LABELS[QUERIES][:, None]).mean()
        assert same_sets == 1.0, f"{name}: only {same_sets:.1%} identical neighbour sets"
        assert round(new, 3) == score, f"{name}: score {new:.3f} != {score}"


def test_no_self_and_best_first():
    """No tile is its own neighbour, and neighbours are sorted most similar first."""
    for name in ["clip", "avg_rgb"]:
        feats = ef.load_feature(name)
        metric = ef.FEATURES[name]["metric"]
        nbrs = va.top_k_neighbours(feats, metric)
        assert not (nbrs == np.arange(len(nbrs))[:, None]).any(), f"{name}: tile is its own neighbour"
        for i in QUERIES[:200]:
            if metric == "cosine":
                s = feats[nbrs[i]] @ feats[i]
            else:
                s = -np.linalg.norm(feats[nbrs[i]].astype(np.float64) - feats[i], axis=1)
            assert np.all(np.diff(s) <= 1e-6), f"{name}: tile {i} neighbours not best-first"


def test_chunk_size_does_not_matter():
    sub = ef.load_feature("clip")[:3000]
    assert np.array_equal(va.top_k_neighbours(sub, "cosine", chunk=1000),
                          va.top_k_neighbours(sub, "cosine", chunk=333))


def test_neighbour_class_matrix_toy():
    labels = np.array([0, 0, 1])
    nbrs = np.array([[1, 2], [0, 2], [0, 1]])   # class-0 tiles: (0,1),(0,1); class-1 tile: (0,0)
    with np.errstate(all="raise"):              # classes 2..9 are empty: must not divide 0/0
        m = va.neighbour_class_matrix(labels, nbrs)
    assert np.allclose(m[0, :2], [0.5, 0.5]) and np.allclose(m[1, :2], [1, 0])
    assert np.all(m[2:] == 0), "empty classes should give rows of zeros"
    assert np.isclose(va.same_class_share(labels, nbrs), 2 / 6)


def test_most_confused_pairs_toy():
    m = np.eye(10) * 0.5
    m[0, 6], m[6, 0], m[8, 3], m[2, 5], m[4, 7] = 0.20, 0.25, 0.10, 0.05, 0.04
    got = [(a, b) for a, b, _ in va.most_confused_pairs(m)]
    assert got == [(6, 0), (8, 3), (2, 5), (4, 7)], got   # (0,6) dropped: same pair as (6,0)


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for t in tests:
        start = time.time()
        t()
        print(f"PASS  {t.__name__}  ({time.time() - start:.1f} s)")
    print(f"All {len(tests)} tests passed.")
