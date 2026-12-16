"""
tests/test_fragility.py  -  checks fragility.py. Needs the cached features.
Run from the project folder:   python tests/test_fragility.py
"""

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the project folder

import numpy as np
from PIL import Image

import extract_features as ef
import fragility as fr
import visual_analysis as va
from config import FEATURES, PROJECT_DIR

META = ef.load_metadata()
SOME = np.sort(np.random.default_rng(3).choice(len(META), 40, replace=False))


def test_untouched_tiles_reproduce_the_cache():
    """Same code, unchanged files: the features must equal the cached ones."""
    for name, f in fr.extract_all(META.iloc[SOME]).items():
        assert np.allclose(f, ef.load_feature(name)[SOME], atol=1e-3), name


def test_resaving_writes_copies_and_leaves_the_originals():
    before = [(PROJECT_DIR / p).read_bytes() for p in META["path"].iloc[SOME]]
    with tempfile.TemporaryDirectory() as folder:
        new = fr.resave(META.iloc[SOME], 75, folder)
        assert list(new["id"]) == list(META["id"].iloc[SOME])
        for old, path in zip(META["path"].iloc[SOME], new["path"]):
            assert Path(path).parent == Path(folder).resolve()
            a, b = (np.asarray(Image.open(p).convert("RGB")).astype(int) for p in (PROJECT_DIR / old, path))
            assert a.shape == b.shape and 0 < np.abs(a - b).mean() < 12       # changed, same picture
    assert before == [(PROJECT_DIR / p).read_bytes() for p in META["path"].iloc[SOME]]


def test_nearest_agrees_with_the_cached_neighbours():
    for name in ["clip", "hist_concat", "avg_rgb"]:
        f = ef.load_feature(name)
        mine = fr.nearest(f[SOME], f, FEATURES[name]["metric"], SOME)
        usual = va.get_neighbours(name)[0][SOME]
        same = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(mine, usual)])
        assert same > 0.99 and not (mine == SOME[:, None]).any(), (name, same)


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for t in tests:
        start = time.time()
        t()
        print(f"PASS  {t.__name__}  ({time.time() - start:.1f} s)")
    print(f"All {len(tests)} tests passed.")
