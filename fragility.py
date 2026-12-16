"""
fragility.py  -  do the scores survive a change that is hard to see: saving the tiles again as JPEG?

Design fixed on 16 Dec 2026 before any neighbour result was seen:
  - 5,400 random tiles (seed 0), saved again as JPEG quality 95 and 75 in a temporary folder
  - A, "all re-saved": queries and candidates are both re-saved, and neighbours come from the sample
    only (as if the whole dataset had been saved again)
  - B, "query re-saved": the re-saved tile searches the original 27,000 tiles, without itself
  - score: share of the 10 nearest neighbours with the same class; plus zero-shot on the same tiles
A starts lower than the full-dataset score because the pool is smaller: compare within a column.
The cached features are only read, never changed.

Run:  python fragility.py            (after extract_features.py; a few minutes)
Writes outputs/analysis/fragility.csv
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import zero_shot as zs
from config import FEATURES, PROJECT_DIR
from extract_features import HANDCRAFTED, extract_clip, extract_handcrafted, load_feature, load_metadata
from visual_analysis import ANALYSIS_DIR, K

SAMPLE = 5400
QUALITIES = [95, 75]


def resave(meta, quality, folder):
    """Save every tile in `meta` again as JPEG; returns a copy of `meta` that points at the new files."""
    folder = Path(folder)
    paths = []
    for tile_id, path in zip(meta["id"], meta["path"]):
        new = folder / f"{tile_id}.jpg"
        with Image.open(PROJECT_DIR / path) as im:
            im.convert("RGB").save(new, "JPEG", quality=quality)
        paths.append(str(new.resolve()))                     # a full path, so the extractors can read it
    return meta.assign(path=paths)


def extract_all(meta):
    """All seven RGB features, made by the same code as the real cache."""
    return {**extract_handcrafted(meta, list(HANDCRAFTED)), "clip": extract_clip(meta)}


def nearest(queries, candidates, metric, own, k=K, chunk=500, seed=0):
    """Positions of the k most similar candidates for each query. own[i] = the position of query i
    itself among the candidates, which is ruled out. Ties are settled in a random order."""
    order = np.random.default_rng(seed).permutation(len(candidates))
    column = np.argsort(order)
    q_all, cand = np.asarray(queries, float), np.asarray(candidates, float)[order]
    out = np.empty((len(q_all), k), int)
    for s in range(0, len(q_all), chunk):
        q = q_all[s:s + chunk]
        sims = q @ cand.T
        if metric == "euclidean":
            sims = 2 * sims - (q ** 2).sum(axis=1)[:, None] - (cand ** 2).sum(axis=1)
        sims[np.arange(len(q)), column[own[s:s + chunk]]] = -np.inf
        out[s:s + chunk] = order[np.argpartition(-sims, k, axis=1)[:, :k]]
    return out


def score_rows(version, feats, originals, sample, labels):
    mine, rows = labels[sample], []
    for name in FEATURES:
        metric = FEATURES[name]["metric"]
        inside = nearest(feats[name], feats[name], metric, np.arange(len(sample)))
        full = nearest(feats[name], originals[name], metric, sample)
        rows.append({"version": version, "score": f"neighbours: {name}",
                     "A_all_resaved": (mine[inside] == mine[:, None]).mean(),
                     "B_query_resaved": (labels[full] == mine[:, None]).mean()})
    for variant in zs.VARIANTS:
        guess, _ = zs.predict(feats["clip"], zs.get_class_vectors(variant))
        rows.append({"version": version, "score": f"zero-shot: {variant}",
                     "A_all_resaved": (guess == mine).mean(), "B_query_resaved": np.nan})
    return rows


def main():
    meta = load_metadata()
    labels = meta["class_idx"].to_numpy()
    sample = np.sort(np.random.default_rng(0).choice(len(meta), SAMPLE, replace=False))
    originals = {name: load_feature(name) for name in FEATURES}
    rows = score_rows("original", {n: f[sample] for n, f in originals.items()}, originals, sample, labels)
    for quality in QUALITIES:
        with tempfile.TemporaryDirectory() as folder:
            feats = extract_all(resave(meta.iloc[sample], quality, folder))
        rows += score_rows(f"JPEG {quality}", feats, originals, sample, labels)
    table = pd.DataFrame(rows)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(ANALYSIS_DIR / "fragility.csv", index=False, float_format="%.5f")
    for column, title in [("A_all_resaved", "A: all sampled tiles re-saved"),
                          ("B_query_resaved", "B: only the query re-saved, against the original 27,000")]:
        wide = table.dropna(subset=[column]).pivot(index="score", columns="version", values=column) * 100
        wide = wide[["original", *[f"JPEG {q}" for q in QUALITIES]]]
        wide["change at 75"] = wide["JPEG 75"] - wide["original"]
        print(f"\n{title} (%)\n{wide.round(1).to_string()}")


if __name__ == "__main__":
    main()
