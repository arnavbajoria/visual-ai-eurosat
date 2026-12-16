"""
geography.py  -  two questions that need each tile's place on the map (locations.csv).

1. Same-place effect: how much of a feature's same-class score comes from neighbours that lie close
   by on the ground (and may share the same satellite image, light and season)?
   We rescore every feature with neighbours closer than 25, 100 and 250 km ruled out.

2. Region test: are PermanentCrop and HerbaceousVegetation tiles confused more in the south?
   RULE FIXED ON 16 DEC 2026, BEFORE ANY RESULT (also in the message of commit 0fbe040):
   - south = tile centre below 45 N; sensitivity checks at 43 N and 47 N; plus a plot against latitude
   - compare WITHIN each class (same class, south vs north), never pooled
   - main measure: share of a tile's 10 colour-histogram (hist_concat) neighbours that belong to the
     other class of the pair; second measure: share from any other class, for all 10 classes
   - 95% intervals: resample whole 1 x 1 degree map cells, because nearby tiles are not independent
   - supported only if BOTH classes are more confused in the south with both intervals above 0
   - also reported with neighbours within 100 km ruled out; the any-neighbour version is the main one

Run:  python geography.py            (after multispectral.py and extract_features.py)
      python geography.py --only same-place
Writes outputs/analysis/same_place_effect.csv, region_test.csv and region_test.png
"""

import argparse
import hashlib
import time

import numpy as np
import pandas as pd

from config import ALL_FEATURES, CLASSES, LOCATIONS_CSV
from extract_features import load_feature, load_metadata
from visual_analysis import ANALYSIS_DIR, K, NEIGHBOUR_DIR, cached_or_compute, feature_stamp

EARTH_KM = 6371.0
DISTANCES = [25, 100, 250]                                  # km; 100 is the main one
REGION_FEATURE = "hist_concat"
PAIR = {"PermanentCrop": "HerbaceousVegetation", "HerbaceousVegetation": "PermanentCrop"}
CUTOFFS = [45, 43, 47]                                      # degrees north; the first is the main one
REPEATS = 2000


# ---------------------------------------------------------------- distance on the ground

def load_locations():
    return pd.read_csv(LOCATIONS_CSV)


def unit_vectors(lat, lon):
    """Each place as a point on a ball of radius 1. The angle between two such points, times the
    Earth's radius, is their distance over the ground."""
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def far_neighbours(feats, metric, xyz, distances, k=K, chunk=1000, seed=0):
    """Like visual_analysis.top_k_neighbours, but tiles closer than d km are ruled out first.
    Returns {d: array (n, k) of neighbour indices, most similar first} for every d."""
    feats = np.asarray(feats, dtype=np.float32 if metric == "cosine" else np.float64)
    n = len(feats)
    order = np.random.default_rng(seed).permutation(n)      # same random tie-breaking as there
    column_of = np.empty(n, dtype=np.int64)
    column_of[order] = np.arange(n)
    cand, cand_xyz = feats[order], xyz[order]
    cand_sq = (cand ** 2).sum(axis=1)
    out = {d: np.empty((n, k), dtype=np.int32) for d in distances}
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        q = feats[s:e]
        if metric == "cosine":
            sims = q @ cand.T
        else:
            sims = -((q ** 2).sum(axis=1)[:, None] + cand_sq[None, :] - 2 * (q @ cand.T))
        sims[np.arange(e - s), column_of[s:e]] = -np.inf
        closeness = xyz[s:e] @ cand_xyz.T                   # cosine of the angle: 1 = same place
        for d in sorted(distances):                         # each step rules out a wider circle
            if d > 0:
                sims[closeness > np.cos(d / EARTH_KM)] = -np.inf
            top = np.argpartition(-sims, k, axis=1)[:, :k]
            top_sims = np.take_along_axis(sims, top, axis=1)
            assert np.isfinite(top_sims).all(), f"fewer than {k} tiles beyond {d} km"
            best_first = np.argsort(-top_sims, axis=1, kind="stable")
            out[d][s:e] = order[np.take_along_axis(top, best_first, axis=1)]
    return out


def get_far_neighbours(name, seed=0):
    """far_neighbours for one feature at 0 km (= any neighbour) and all DISTANCES, cached."""
    distances = [0, *DISTANCES]
    settings = {**feature_stamp(name), "distances": distances, "k": K, "seed": seed,
                "locations": hashlib.md5(LOCATIONS_CSV.read_bytes()).hexdigest()}

    def compute():
        places = load_locations()
        found = far_neighbours(load_feature(name), ALL_FEATURES[name]["metric"],
                               unit_vectors(places["lat"], places["lon"]), distances, seed=seed)
        return {f"km{d}": idx for d, idx in found.items()}

    arrays, _ = cached_or_compute(NEIGHBOUR_DIR, f"{name}_far_k{K}_seed{seed}", settings, compute)
    return {d: arrays[f"km{d}"] for d in distances}


# ---------------------------------------------------------------- 1. same-place effect

def same_place_table(labels):
    places = load_locations()
    xyz = unit_vectors(places["lat"], places["lon"])
    rows = []
    for name in ALL_FEATURES:
        start = time.time()
        found = get_far_neighbours(name)
        row = {"feature": name, "any": (labels[found[0]] == labels[:, None]).mean()}
        for d in DISTANCES:
            row[f"beyond_{d}km"] = (labels[found[d]] == labels[:, None]).mean()
        row["drop_at_100km"] = row["any"] - row["beyond_100km"]
        near = (xyz[found[0]] * xyz[:, None, :]).sum(axis=2)
        row["neighbours_within_100km"] = (near > np.cos(100 / EARTH_KM)).mean()
        rows.append(row)
        print(f"  {name:12s} done ({time.time() - start:.0f} s)", flush=True)
    return pd.DataFrame(rows).sort_values("beyond_100km", ascending=False)


# ---------------------------------------------------------------- 2. region test

def south_minus_north(value, south, cell, repeats=REPEATS, seed=0):
    """Mean of `value` in the south, in the north, their difference, and a 95% interval for the
    difference made by redrawing whole map cells (with replacement) within each side."""
    rng = np.random.default_rng(seed)
    means, draws = [], []
    for side in [south, ~south]:
        g = pd.DataFrame({"cell": cell[side], "v": value[side]}).groupby("cell")["v"].agg(["sum", "size"])
        pick = rng.integers(0, len(g), size=(repeats, len(g)))
        total, count = g["sum"].to_numpy()[pick].sum(axis=1), g["size"].to_numpy()[pick].sum(axis=1)
        means.append(value[side].mean())
        draws.append(total / count)
    low, high = np.percentile(draws[0] - draws[1], [2.5, 97.5])
    return means[0], means[1], means[0] - means[1], low, high


def confusion(labels, idx, other=None):
    """Per tile: share of its neighbours from class `other`, or from any wrong class if None."""
    if other is None:
        return (labels[idx] != labels[:, None]).mean(axis=1)
    return (labels[idx] == CLASSES.index(other)).mean(axis=1)


def region_table(labels, places, found):
    lat = places["lat"].to_numpy()
    cell = (np.floor(lat) * 1000 + np.floor(places["lon"].to_numpy())).astype(int)
    rows = []
    for d, version in [(0, "any neighbour"), (100, "none within 100 km")]:
        measures = [(c, other) for c, other in PAIR.items()] + [(c, None) for c in CLASSES]
        for cls, other in measures:
            mine = labels == CLASSES.index(cls)
            value = confusion(labels, found[d], other)[mine]
            for cutoff in CUTOFFS:
                south = lat[mine] < cutoff
                s, n, diff, low, high = south_minus_north(value, south, cell[mine])
                rows.append({"version": version, "class": cls, "confused_with": other or "any other class",
                             "cutoff": cutoff, "n_south": south.sum(), "n_north": (~south).sum(),
                             "cells_south": len(np.unique(cell[mine][south])),
                             "cells_north": len(np.unique(cell[mine][~south])),
                             "south": s, "north": n, "difference": diff, "low": low, "high": high})
    return pd.DataFrame(rows)


def plot_latitude(labels, places, found, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lat = places["lat"].to_numpy()
    edges = np.arange(34, 62, 2)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey="row")
    for col, (cls, other) in enumerate(PAIR.items()):
        for r, target in enumerate([other, None]):
            ax = axes[r, col]
            for d, name, colour, style in [(0, "any neighbour", "#0072B2", "-"),
                                           (100, "none within 100 km", "#D55E00", "--")]:
                v = 100 * confusion(labels, found[d], target)
                xs, ys = [], []
                for a in edges[:-1]:
                    m = (labels == CLASSES.index(cls)) & (lat >= a) & (lat < a + 2)
                    if m.sum() >= 30:
                        xs.append(a + 1); ys.append(v[m].mean())
                        if r == 0 and d == 0:
                            ax.annotate(f"{m.sum()}", (a + 1, 0), xytext=(0, 3), fontsize=7,
                                        textcoords="offset points", ha="center", color="#555555")
                ax.plot(xs, ys, style, marker="o", color=colour, linewidth=2, markersize=5, label=name)
            for c in CUTOFFS:
                ax.axvline(c, color="#888888", linewidth=1.4 if c == CUTOFFS[0] else 0.6, linestyle=":")
            ax.set_title(f"{cls}: neighbours that are {target or 'any other class'}", fontsize=9.5)
            ax.set_ylim(bottom=0); ax.grid(axis="y", color="#e5e5e5"); ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel("% of the 10 neighbours")
            if r == 1:
                ax.set_xlabel("latitude (degrees north, 2-degree bands)")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Colour-histogram confusion against latitude (dotted: 43, 45, 47 N; small numbers: tiles; "
                 "bands under 30 tiles left out)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Same-place effect and region test.")
    ap.add_argument("--only", choices=["same-place", "region"])
    args = ap.parse_args()
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    meta, places = load_metadata(), load_locations()
    assert places["id"].equals(meta["id"]), "locations.csv and metadata.csv list different tiles"
    labels = meta["class_idx"].to_numpy()
    pd.set_option("display.width", 220, "display.max_columns", 30)

    if args.only != "region":
        print(f"Same-class share of the {K} nearest neighbours, all {len(meta):,} tiles")
        table = same_place_table(labels)
        table.to_csv(ANALYSIS_DIR / "same_place_effect.csv", index=False, float_format="%.4f")
        print((table.set_index("feature") * 100).round(1).to_string())

    if args.only != "same-place":
        found = get_far_neighbours(REGION_FEATURE)
        table = region_table(labels, places, found)
        table.to_csv(ANALYSIS_DIR / "region_test.csv", index=False, float_format="%.4f")
        plot_latitude(labels, places, found, ANALYSIS_DIR / "region_test.png")
        show = table.copy()
        show[["south", "north", "difference", "low", "high"]] *= 100
        pair = show["confused_with"] != "any other class"
        print("\nMain measure: the PermanentCrop / HerbaceousVegetation pair (%)")
        print(show[pair].round(1).to_string(index=False))
        print(f"\nSecond measure: any other class, {CUTOFFS[0]} N (%)")
        print(show[~pair & (show["cutoff"] == CUTOFFS[0])].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
