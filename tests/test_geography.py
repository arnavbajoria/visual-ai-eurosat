"""
tests/test_geography.py  -  checks geography.py.

Needs locations.csv and the cached features (run extract_features.py and multispectral.py first).
Run from the project folder:   python tests/test_geography.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the project folder

import numpy as np
import pandas as pd

import extract_features as ef
import geography as geo
import visual_analysis as va
from config import ALL_FEATURES, CLASSES

PLACES = geo.load_locations()
XYZ = geo.unit_vectors(PLACES["lat"], PLACES["lon"])


def km(a, b):
    """Distance from pyproj's exact ellipsoid: an independent second opinion."""
    from pyproj import Geod
    la, lo = PLACES["lat"].to_numpy(), PLACES["lon"].to_numpy()
    return np.abs(Geod(ellps="WGS84").inv(lo[a], la[a], lo[b], la[b])[2]) / 1000


def test_distance_agrees_with_pyproj():
    a, b = np.random.default_rng(0).integers(0, len(PLACES), (2, 500))
    ours = geo.EARTH_KM * np.arccos(np.clip((XYZ[a] * XYZ[b]).sum(axis=1), -1, 1))
    far = km(a, b) > 1
    assert (np.abs(ours[far] / km(a, b)[far] - 1) < 0.006).all()      # ball vs ellipsoid: under 0.6%


def test_zero_km_gives_the_usual_neighbours():
    """Same similarity as the cached neighbours everywhere (a tie may pick a different tile)."""
    for name in ["clip", "ms_stats", "hist_concat"]:
        ours = geo.get_far_neighbours(name)[0]
        usual = va.get_neighbours(name)[0]
        assert (ours == usual).mean() > 0.999, name


def test_far_neighbours_by_brute_force():
    rows = np.random.default_rng(1).integers(0, len(PLACES), 15)
    everyone = np.arange(len(PLACES))
    for name in ["clip", "ms_stats"]:
        f = ef.load_feature(name).astype(np.float64)
        found = geo.get_far_neighbours(name)
        for i in rows:
            sim = f @ f[i] if ALL_FEATURES[name]["metric"] == "cosine" else -np.linalg.norm(f - f[i], axis=1)
            dist = geo.EARTH_KM * np.arccos(np.clip(XYZ @ XYZ[i], -1, 1))
            for d in geo.DISTANCES:
                allowed = (dist >= d) & (everyone != i)
                assert dist[found[d][i]].min() >= d - 1e-6, (name, i, d)
                best = np.sort(sim[allowed])[::-1][:10]
                assert np.allclose(np.sort(sim[found[d][i]])[::-1], best, atol=1e-5), (name, i, d)


def made_up(effect, seed):
    """300 cells with 10 tiles each; tiles in one cell share a value, as real nearby tiles may."""
    rng = np.random.default_rng(seed)
    cell = np.repeat(np.arange(300), 10)
    south = cell < 100
    value = 0.3 + effect * south + np.repeat(rng.normal(0, 0.1, 300), 10) + rng.normal(0, 0.05, 3000)
    return value, south, cell


def test_region_interval_finds_a_planted_effect_and_not_a_missing_one():
    s, n, diff, low, high = geo.south_minus_north(*made_up(0.1, 0))
    assert 0.05 < low < 0.1 < high < 0.15 and abs(diff - (s - n)) < 1e-12
    assert geo.south_minus_north(*made_up(-0.1, 0))[4] < 0            # direction: south MINUS north
    misses = 0
    for seed in range(200):                                          # no effect: ~5% false alarms
        _, _, _, low, high = geo.south_minus_north(*made_up(0, seed), repeats=400)
        misses += low > 0 or high < 0
    assert misses <= 22, misses


def test_confusion_by_hand():
    pc, hv, forest = (CLASSES.index(c) for c in ["PermanentCrop", "HerbaceousVegetation", "Forest"])
    labels = np.array([pc, hv, hv, forest, pc])
    idx = np.array([[1, 2, 3, 4]])
    assert geo.confusion(labels[:1].repeat(1), np.zeros((1, 4), int), None)[0] == 0
    assert (labels[idx] == hv).mean() == 0.5
    full = np.vstack([idx, np.zeros((4, 4), int)])
    assert geo.confusion(labels, full, "HerbaceousVegetation")[0] == 0.5
    assert geo.confusion(labels, full)[0] == 0.75


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for t in tests:
        start = time.time()
        t()
        print(f"PASS  {t.__name__}  ({time.time() - start:.1f} s)")
    print(f"All {len(tests)} tests passed.")
