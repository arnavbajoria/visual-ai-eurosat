"""
tests/test_zero_shot.py  -  checks zero_shot.py.

The test_made_up_* tests need no data. The test_real_* tests need the cached CLIP features.
Run from the project folder:   python tests/test_zero_shot.py            (all)
                               python tests/test_zero_shot.py made_up    (made-up data only)
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the project folder

import numpy as np
import pandas as pd

import extract_features as ef
import zero_shot as zs
from config import CLASSES


def test_made_up_rules_cover_every_class_and_stay_fixed():
    for names, templates in zs.VARIANTS.values():
        assert set(names) == set(CLASSES) and len(set(names.values())) == 10
        assert all(t.count("{}") == 1 for t in templates)
    assert list(zs.VARIANTS) == ["satellite", "aerial", "photo", "ensemble", "openai"]
    assert zs.MAIN == "satellite" and zs.PAPER_ACCURACY == 0.494
    import grid_generator as gg
    assert zs.TEMPLATES["satellite"] == gg.TEXT_TEMPLATE           # same wording as the text search


def test_made_up_tiles_get_the_closest_sentence():
    texts = np.eye(10, 16)                                         # ten sentences at right angles
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 10, 500)
    tiles = texts[truth] + rng.normal(0, 0.05, (500, 16))
    guess, scores = zs.predict(tiles / np.linalg.norm(tiles, axis=1, keepdims=True), texts)
    assert (guess == truth).all() and scores.shape == (500, 10)


def test_made_up_ensemble_by_hand():
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([[0.0, 1.0], [0.0, 1.0]])
    assert np.allclose(zs.average_vectors([a, b]), [[2 ** -0.5, 2 ** -0.5], [0, 1]])
    said = []
    def embed(text):
        said.append(text)
        v = np.random.default_rng(len(text)).normal(size=8)
        return v / np.linalg.norm(v)
    v = zs.class_vectors("ensemble", embed)
    assert len(said) == 30 and v.shape == (10, 8) and np.allclose(np.linalg.norm(v, axis=1), 1)
    assert said[CLASSES.index("River")] == "a satellite photo of a river"


def test_made_up_confusion_matrix_by_hand():
    m = zs.confusion_matrix(np.array([0, 0, 0, 0, 1]), np.array([0, 0, 0, 2, 1]))
    assert m[0, 0] == 0.75 and m[0, 2] == 0.25 and m[2, 0] == 0 and m[1, 1] == 1     # row = true class


def test_made_up_disagreement_tiles_skip_the_listed_ones():
    meta = pd.DataFrame({"id": [f"T{i}" for i in range(20)]})
    labels, guess = np.zeros(20, int), np.array([1] * 10 + [0] * 10)
    skip = [f"T{i}" for i in range(6)]                             # leaves only T6..T9
    for seed in range(20):
        _, _, _, tiles = zs.pick_disagreements(meta, labels, guess, [(0, 1, 0.5)], skip, seed=seed)[0]
        assert len(set(tiles)) == 3 and set(tiles) <= {6, 7, 8, 9}


def real():
    meta = ef.load_metadata()
    return meta, meta["class_idx"].to_numpy(), ef.load_feature("clip")


def test_real_accuracy_a_second_way():
    """sklearn's counts and a plain loop over some tiles against the saved table."""
    from sklearn.metrics import accuracy_score, confusion_matrix
    meta, labels, tiles = real()
    saved = pd.read_csv(zs.ANALYSIS_DIR / "zero_shot_accuracy.csv").set_index("variant")
    for variant in zs.VARIANTS:
        texts = zs.get_class_vectors(variant)
        guess, _ = zs.predict(tiles, texts)
        assert abs(accuracy_score(labels, guess) - saved.loc[variant, "accuracy"]) < 1e-5
        assert np.allclose(confusion_matrix(labels, guess, normalize="true"), zs.confusion_matrix(labels, guess))
        for i in range(0, len(tiles), 1000):
            assert guess[i] == max(range(10), key=lambda c: float(np.dot(tiles[i].astype(float), texts[c])))


def test_real_wrong_class_names_score_badly():
    """Giving each class another class's sentence must average (1 - accuracy) / 9, below chance."""
    _, labels, tiles = real()
    guess, _ = zs.predict(tiles, zs.get_class_vectors(zs.MAIN))
    right = (guess == labels).mean()
    shifted = [(((guess + s) % 10) == labels).mean() for s in range(1, 10)]
    assert abs(np.mean(shifted) - (1 - right) / 9) < 1e-12 and right > 2 * np.mean(shifted)


def test_real_blind_check_tiles_not_shown():
    shown = pd.read_csv(zs.ANALYSIS_DIR / "zero_shot_disagreements.csv")
    assert len(shown) == 12 and not set(shown["id"]) & set(pd.read_csv(zs.SORTING_CSV)["id"])
    assert (shown["label"] != shown["zero_shot"]).all() and (shown["cosine_zero_shot"] >= shown["cosine_label"]).all()


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_" + only) and callable(f)]
    for t in tests:
        start = time.time()
        t()
        print(f"PASS  {t.__name__}  ({time.time() - start:.1f} s)")
    print(f"All {len(tests)} tests passed.")
