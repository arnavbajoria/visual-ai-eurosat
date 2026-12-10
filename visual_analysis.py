"""
visual_analysis.py  -  Step 3: how well does each feature group tiles by land-use class?

  1. Top-10 neighbours of EVERY tile for every cached feature, computed in chunks
     (never the ~3 GB full 27,000 x 27,000 similarity matrix).
  2. Per-class same-class rate: for tiles of class c, what share of their 10 nearest
     neighbours are also class c?
  3. Neighbour-class matrix (a "confusion matrix" for a nearest-neighbour search) for CLIP
     and the best colour feature: row = class of the query tile, column = class of its
     neighbours, each row sums to 100%. The diagonal is the per-class rate from step 2.
  4. Histogram resolution experiment: joint 4/8/16 bins per channel versus concatenated
     8/16/32 bins per channel, to separate "joint vs separate channels" from "bin width".
  5. Example tiles for the most-confused class pairs, so we look at real images before
     calling anything a finding.

Everything is written to outputs/analysis/ (CSV tables + PNG figures).

Usage (from the project folder, with the virtual environment active):
    python visual_analysis.py
    python visual_analysis.py --skip-resolution     # skip step 4
    python visual_analysis.py --seed 1              # different random tie-breaking
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")                    # draw straight to files, no window
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from config import CLASSES, FEATURES, OUTPUT_DIR
from extract_features import (hist_concat, hist_joint, l2_normalise, load_feature,
                              load_metadata, load_rgb)

ANALYSIS_DIR = OUTPUT_DIR / "analysis"
K = 10                                                    # neighbours per tile
COLOUR_FEATURES = ["avg_rgb", "hist_joint", "hist_concat"]

# Chart colours: one-hue blue ramp for magnitudes, blue/orange for two series.
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9c9c9c", "#191919"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"])
SHORT = {"HerbaceousVegetation": "HerbVegetation"}        # fits under a 128 px tile


# ---------------------------------------------------------------- 1. neighbours

def top_k_neighbours(feats, metric, k=K, chunk=1000, seed=0):
    """For every tile, the indices of its k most similar OTHER tiles, most similar first.

    Works on 1,000 query rows at a time: each slice is a 1,000 x 27,000 similarity table
    (~100 MB). We keep each row's best k and discard the rest.

    Ties: some tiles have exactly equal similarity (e.g. 553 SeaLake tiles whose pixels all fall
    in ONE 8x8x8 colour bin). If ties were settled by file position, the class-sorted order of
    metadata.csv would favour same-class tiles. So the candidates are first put in a fixed random
    order (reproducible from `seed`); a tie is then settled by that random order instead."""
    # Euclidean uses 64-bit numbers: the |a|^2 + |b|^2 - 2a.b shortcut subtracts nearly equal
    # values for near-identical tiles, and 32-bit rounding then mis-orders close neighbours.
    feats = np.asarray(feats, dtype=np.float32 if metric == "cosine" else np.float64)
    n = len(feats)
    order = np.random.default_rng(seed).permutation(n)   # column c holds tile order[c]
    column_of = np.empty(n, dtype=np.int64)
    column_of[order] = np.arange(n)                       # where each tile sits among the columns
    cand = feats[order]
    cand_sq = (cand ** 2).sum(axis=1)                     # only used for euclidean
    out = np.empty((n, k), dtype=np.int32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        q = feats[s:e]
        if metric == "cosine":
            sims = q @ cand.T                             # unit vectors: dot product = cosine
        else:
            # squared distance |a-b|^2 = |a|^2 + |b|^2 - 2 a.b ; minus sign: bigger = more similar
            sims = -((q ** 2).sum(axis=1)[:, None] + cand_sq[None, :] - 2 * (q @ cand.T))
        sims[np.arange(e - s), column_of[s:e]] = -np.inf  # a tile is not its own neighbour
        top = np.argpartition(-sims, k, axis=1)[:, :k]     # the k best columns, in no order
        best_first = np.argsort(-np.take_along_axis(sims, top, axis=1), axis=1, kind="stable")
        out[s:e] = order[np.take_along_axis(top, best_first, axis=1)]   # columns -> tile numbers
    return out


# ---------------------------------------------------------------- 2 + 3. class statistics

def neighbour_class_matrix(labels, nbrs):
    """M[a, b] = share of the neighbours of class-a tiles that are class b (rows sum to 1)."""
    c = len(CLASSES)
    query_class = np.repeat(labels, nbrs.shape[1])        # one entry per (tile, neighbour)
    nbr_class = labels[nbrs].ravel()
    counts = np.bincount(query_class * c + nbr_class, minlength=c * c).reshape(c, c)
    totals = counts.sum(axis=1, keepdims=True)
    # a class with no tiles (possible on a subset) gets a row of zeros instead of 0/0
    return np.divide(counts, totals, out=np.zeros((c, c)), where=totals > 0)


def same_class_share(labels, nbrs):
    return (labels[nbrs] == labels[:, None]).mean()


# ---------------------------------------------------------------- charts

def save_heatmap(values, row_labels, col_labels, title, caption, path, xlabel="", ylabel=""):
    """Annotated heatmap of percentages (values given as 0-1)."""
    pct = 100 * np.asarray(values)
    h, w = pct.shape
    fig, ax = plt.subplots(figsize=(1.0 + 0.78 * w, 1.6 + 0.5 * h), dpi=150)
    ax.imshow(pct, cmap=BLUE_RAMP, vmin=0, vmax=100, aspect="auto")
    for i in range(h):
        for j in range(w):
            ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if pct[i, j] > 55 else INK)
    ax.set_xticks(range(w), col_labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(h), row_labels, fontsize=8)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, loc="left")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(0.01, 0.01, caption, fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_resolution(df, path):
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for kind, colour in [("joint", BLUE), ("concat", ORANGE)]:
        d = df[df["kind"] == kind].sort_values("bins_per_channel")
        ax.plot(d["bins_per_channel"], 100 * d["overall"], color=colour, lw=2,
                marker="o", ms=7, label=f"{kind} histogram")
        for _, r in d.iterrows():                         # joint labels above, concat below
            ax.annotate(f"{r['dims']} numbers", (r["bins_per_channel"], 100 * r["overall"]),
                        textcoords="offset points", xytext=(0, 10 if kind == "joint" else -16),
                        ha="center", fontsize=7, color="#666666")
        last = d.iloc[-1]
        ax.annotate(kind, (last["bins_per_channel"], 100 * last["overall"]),
                    textcoords="offset points", xytext=(10, -3), fontsize=9, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 8, 16, 32], ["4", "8", "16", "32"])
    ax.set_xlim(3, 48)
    ax.set_ylim(100 * df["overall"].min() - 3, 100 * df["overall"].max() + 3)   # room for labels
    ax.set_xlabel("Bins per colour channel (bin width = 256 / bins levels)", fontsize=9)
    ax.set_ylabel("Same-class share of top-10 neighbours (%)", fontsize=9)
    ax.set_title("Colour histograms: neighbour same-class share by bins per channel",
                 fontsize=10, loc="left")
    ax.grid(color="#e5e5e5", lw=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, 0.01, "All 27,000 tiles used as queries; cosine similarity on L2-normalised histograms.",
             fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- 4. resolution experiment

def resolution_experiment(meta, labels, seed=0):
    variants = [("joint", 4), ("joint", 8), ("joint", 16),
                ("concat", 8), ("concat", 16), ("concat", 32)]
    funcs = {"joint": hist_joint, "concat": hist_concat}
    dims = {(kind, b): (b ** 3 if kind == "joint" else 3 * b) for kind, b in variants}
    arrays = {v: np.zeros((len(meta), dims[v]), dtype=np.float32) for v in variants}

    start = time.time()
    for i, rel in enumerate(meta["path"]):                # open each image once
        img = load_rgb(rel)
        for kind, b in variants:
            arrays[(kind, b)][i] = funcs[kind](img, bins=b)
    print(f"  histograms for {len(variants)} variants done in {time.time() - start:.0f} s")

    # Sanity check: the two variants that already exist must equal the cached features.
    for (kind, b), name in [(("joint", 8), "hist_joint"), (("concat", 32), "hist_concat")]:
        same = np.allclose(l2_normalise(arrays[(kind, b)]), load_feature(name), atol=1e-6)
        print(f"  check: {kind} {b} bins == cached {name}: {same}")
        assert same, "experiment code does not reproduce the cached feature"

    rows = []
    for kind, b in variants:
        feats = l2_normalise(arrays.pop((kind, b)))       # pop: free memory as we go
        nbrs = top_k_neighbours(feats, "cosine", seed=seed)
        m = neighbour_class_matrix(labels, nbrs)
        rows.append({"kind": kind, "bins_per_channel": b, "bin_width": 256 // b,
                     "dims": dims[(kind, b)], "overall": same_class_share(labels, nbrs),
                     **{c: m[i, i] for i, c in enumerate(CLASSES)}})
        print(f"  {kind:6s} {b:2d} bins/channel ({dims[(kind, b)]:4d} numbers): "
              f"{rows[-1]['overall']:.1%}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 5. confused-pair examples

def most_confused_pairs(matrix, n_pairs=4):
    """Largest off-diagonal cells, one per unordered class pair (keeping the larger direction)."""
    off = matrix.copy()
    np.fill_diagonal(off, 0)
    pairs, seen = [], set()
    for flat in np.argsort(-off, axis=None):
        a, b = divmod(int(flat), len(CLASSES))
        if frozenset((a, b)) in seen:
            continue
        seen.add(frozenset((a, b)))
        pairs.append((a, b, off[a, b]))
        if len(pairs) == n_pairs:
            break
    return pairs


def pick_examples(labels, nbrs, a, b, n_examples=3, min_hits=5, seed=0):
    """Class-a tiles with at least `min_hits` of their neighbours in class b (random, fixed seed).
    Falls back to the class-a tiles with the most class-b neighbours if too few qualify."""
    in_a = np.flatnonzero(labels == a)
    hits = (labels[nbrs[in_a]] == b).sum(axis=1)
    qualified = in_a[hits >= min_hits]
    if len(qualified) >= n_examples:
        chosen = np.random.default_rng(seed).choice(qualified, n_examples, replace=False)
    else:
        chosen = in_a[np.argsort(-hits, kind="stable")[:n_examples]]
    return np.sort(chosen), len(qualified)


def draw_confused_pairs(meta, labels, nbrs, pairs, feature, path, n_show=8, scale=2):
    tile = 64 * scale
    label_h, gap, margin, header_h = 18, 20, 16, 30
    font = ImageFont.load_default(size=12)
    font_b = ImageFont.load_default(size=14)
    blocks, records = [], []

    for a, b, share in pairs:
        examples, n_qualified = pick_examples(labels, nbrs, a, b)
        rows = len(examples)
        width = margin * 2 + tile * (n_show + 1) + gap + 4 * n_show
        block = Image.new("RGB", (width, header_h + rows * (tile + label_h + 10)), "white")
        d = ImageDraw.Draw(block)
        d.text((margin, 6), f"{CLASSES[a]} -> {CLASSES[b]}: {share:.1%} of {CLASSES[a]} neighbours "
               f"are {CLASSES[b]}  ({n_qualified} {CLASSES[a]} tiles have >= 5 of 10 such neighbours)",
               fill=INK, font=font_b)
        for r, q in enumerate(examples):
            y = header_h + r * (tile + label_h + 10)
            items = [(q, "query")] + [(int(j), "nbr") for j in nbrs[q, :n_show]]
            x = margin
            for idx, role in items:
                img = Image.fromarray(load_rgb(meta.loc[idx, "path"])).resize((tile, tile), Image.NEAREST)
                cls = labels[idx]
                if role == "query":
                    colour, text = INK, f"{meta.loc[idx, 'id']} {SHORT.get(CLASSES[cls], CLASSES[cls])}"
                else:
                    colour = ORANGE if cls == b else BLUE if cls == a else GREY
                    text = SHORT.get(CLASSES[cls], CLASSES[cls])
                d.rectangle([x - 3, y - 3, x + tile + 2, y + tile + 2], outline=colour, width=3)
                block.paste(img, (x, y))
                d.text((x, y + tile + 4), text, fill=INK, font=font)
                x += tile + (gap if role == "query" else 4)
            records.append({"feature": feature, "query_class": CLASSES[a], "confused_with": CLASSES[b],
                            "pair_share": round(share, 4), "query_id": meta.loc[q, "id"],
                            "query_index": int(q),
                            "neighbours_in_confused_class": int((labels[nbrs[q]] == b).sum()),
                            "neighbour_ids": " ".join(meta.loc[nbrs[q], "id"])})
        blocks.append(block)

    legend_h = 34
    width = max(bl.width for bl in blocks)
    canvas = Image.new("RGB", (width, legend_h + sum(bl.height + 14 for bl in blocks)), "white")
    d = ImageDraw.Draw(canvas)
    d.text((margin, 8), f"Feature: {feature}.  Left: query tile.  Right: its {n_show} nearest neighbours, "
           "most similar first.  Orange border = the confused class, blue = query's own class, "
           "grey = other.  Tiles enlarged 2x (no smoothing).", fill=INK, font=font)
    y = legend_h
    for bl in blocks:
        canvas.paste(bl, (0, y))
        y += bl.height + 14
    canvas.save(path)
    return records


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Per-class quality, confusion and histogram experiments.")
    ap.add_argument("--skip-resolution", action="store_true", help="skip the histogram experiment")
    ap.add_argument("--seed", type=int, default=0, help="seed for random tie-breaking")
    args = ap.parse_args()

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()
    labels = meta["class_idx"].to_numpy()
    assert [CLASSES[i] for i in labels[[0, -1]]] == [meta["class"].iloc[0], meta["class"].iloc[-1]]

    # 1. neighbours for every feature
    print(f"Top-{K} neighbours of all {len(meta):,} tiles, per feature:")
    nbrs, matrices = {}, {}
    for name in FEATURES:
        start = time.time()
        nbrs[name] = top_k_neighbours(load_feature(name), FEATURES[name]["metric"], seed=args.seed)
        matrices[name] = neighbour_class_matrix(labels, nbrs[name])
        print(f"  {name:12s} {same_class_share(labels, nbrs[name]):6.1%}   ({time.time() - start:.1f} s)")

    # 2. per-class same-class rate
    table = pd.DataFrame({name: {**{c: matrices[name][i, i] for i, c in enumerate(CLASSES)},
                                 "ALL TILES": same_class_share(labels, nbrs[name])}
                          for name in FEATURES}).T
    table = table.sort_values("ALL TILES", ascending=False)
    table.to_csv(ANALYSIS_DIR / "per_class_same_class.csv", float_format="%.4f")
    save_heatmap(table.to_numpy(), table.index, [SHORT.get(c, c) for c in table.columns],
                 f"Share of each tile's {K} nearest neighbours that have its class (%)",
                 "Rows: features (best first). Columns: class of the query tile. "
                 "All 27,000 tiles used as queries. Chance ~10%.",
                 ANALYSIS_DIR / "per_class_same_class.png", xlabel="Class of the query tile")
    print("\nPer-class same-class share (%):")
    print((100 * table).round(1).to_string())

    # 3. neighbour-class matrices: CLIP and the best colour feature
    best_colour = max(COLOUR_FEATURES, key=lambda n: same_class_share(labels, nbrs[n]))
    print(f"\nBest colour feature (by overall score): {best_colour}")
    short = [SHORT.get(c, c) for c in CLASSES]
    for name in ["clip", best_colour]:
        pd.DataFrame(matrices[name], index=CLASSES, columns=CLASSES).to_csv(
            ANALYSIS_DIR / f"confusion_{name}.csv", float_format="%.4f")
        save_heatmap(matrices[name], short, short,
                     f"{FEATURES[name]['label']}: class of the {K} nearest neighbours (%)",
                     "Row = class of the query tile; column = class of its neighbours; "
                     "each row sums to 100. Nearest-neighbour search, not a trained classifier.",
                     ANALYSIS_DIR / f"confusion_{name}.png",
                     xlabel="Class of neighbour", ylabel="Class of query tile")

    # 5. example tiles for the most-confused pairs
    records = []
    for name in ["clip", best_colour]:
        pairs = most_confused_pairs(matrices[name])
        print(f"\nMost-confused pairs for {name}:")
        for a, b, share in pairs:
            print(f"  {CLASSES[a]:20s} -> {CLASSES[b]:20s} {share:6.1%}")
        records += draw_confused_pairs(meta, labels, nbrs[name], pairs, name,
                                       ANALYSIS_DIR / f"confused_pairs_{name}.png")
    pd.DataFrame(records).to_csv(ANALYSIS_DIR / "confused_pair_examples.csv", index=False)

    # 4. histogram resolution experiment
    if not args.skip_resolution:
        print("\nHistogram resolution experiment:")
        res = resolution_experiment(meta, labels, seed=args.seed)
        res.to_csv(ANALYSIS_DIR / "histogram_resolution.csv", index=False, float_format="%.4f")
        plot_resolution(res, ANALYSIS_DIR / "histogram_resolution.png")

    print(f"\nSaved tables and figures in {ANALYSIS_DIR.relative_to(ANALYSIS_DIR.parents[1])}/")


if __name__ == "__main__":
    main()
