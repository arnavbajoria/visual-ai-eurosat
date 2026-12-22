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
  6. Outliers from the CLIP neighbours: tiles whose neighbours are mostly another class
     (possible label/boundary cases) and isolated tiles (nothing looks much like them).
  7. 2D maps of the CLIP features: PCA, t-SNE and UMAP.

Neighbour lists and map coordinates are cached in cache/neighbours/ and cache/maps/
(the apps load them with get_neighbours() and get_map()). Tables and figures are written
to outputs/analysis/.

Usage (from the project folder, with the virtual environment active):
    python visual_analysis.py
    python visual_analysis.py --skip-resolution     # skip step 4
    python visual_analysis.py --skip-maps           # skip step 7 (t-SNE takes minutes the first time)
    python visual_analysis.py --seed 1              # different random tie-breaking
"""

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")                    # draw straight to files, no window
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from config import ALL_FEATURES, CACHE_DIR, CLASSES, FEATURES, OUTPUT_DIR, script_that_builds
from extract_features import (hist_concat, hist_joint, l2_normalise, load_feature,
                              load_metadata, load_rgb, read_manifest)

ANALYSIS_DIR = OUTPUT_DIR / "analysis"
NEIGHBOUR_DIR = CACHE_DIR / "neighbours"
MAP_DIR = CACHE_DIR / "maps"
ANALYSIS_VERSION = 1      # bump if the neighbour or map code changes, so old caches are rebuilt
K = 10                                                    # neighbours per tile
COLOUR_FEATURES = ["avg_rgb", "hist_joint", "hist_concat"]

# Chart colours: one-hue blue ramp for magnitudes, blue/orange for two series.
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9c9c9c", "#191919"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"])
SHORT = {"HerbaceousVegetation": "HerbVegetation"}        # fits under a 128 px tile


# ---------------------------------------------------------------- 1. neighbours

def top_k_neighbours(feats, metric, k=K, chunk=1000, seed=0, return_sims=False):
    """For every tile, the indices of its k most similar OTHER tiles, most similar first.
    With return_sims=True, also their similarity values (cosine for cosine features;
    minus the euclidean distance for euclidean ones, so bigger = more similar either way).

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
    out_sim = np.empty((n, k), dtype=np.float64)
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
        top_sims = np.take_along_axis(sims, top, axis=1)
        best_first = np.argsort(-top_sims, axis=1, kind="stable")
        out[s:e] = order[np.take_along_axis(top, best_first, axis=1)]   # columns -> tile numbers
        out_sim[s:e] = np.take_along_axis(top_sims, best_first, axis=1)
    if not return_sims:
        return out
    if metric != "cosine":
        out_sim = -np.sqrt(np.maximum(-out_sim, 0))       # -(squared distance) -> -distance
    return out, out_sim.astype(np.float32)


# ---------------------------------------------------------------- caching neighbours and maps

def feature_stamp(name):
    """Identifies the exact cached feature file a result is computed from. If the feature is
    ever re-extracted its 'created' time changes, so results built on the old one are stale."""
    entry = read_manifest().get(name)
    if entry is None:
        raise FileNotFoundError(f"'{name}' is not in the feature cache. "
                                f"Run:  python {script_that_builds(name)}")
    return {"feature": name, "rows": entry["shape"][0], "fingerprint": entry["fingerprint"],
            "feature_version": entry["version"], "feature_created": entry["created"],
            "analysis_version": ANALYSIS_VERSION}


def cached_or_compute(folder, key, settings, compute):
    """Load folder/<key>.npz if the manifest says it was made with exactly `settings`;
    otherwise run compute() (returns a dict of arrays), save the result and record `settings`.
    Same idea as the feature cache in extract_features.py. Returns (arrays, loaded_from_cache)."""
    manifest_path = folder / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        manifest = {}                                     # missing or corrupt: trust nothing
    path = folder / f"{key}.npz"
    if manifest.get(key) == settings and path.exists():
        try:
            with np.load(path) as f:
                arrays = {name: f[name] for name in f.files}
            if all(len(a) == settings["rows"] for a in arrays.values()):
                return arrays, True
        except Exception:
            pass                                          # unreadable file: rebuild it
    arrays = compute()
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{key}.tmp.npz"
    np.savez(tmp, **arrays)
    tmp.replace(path)                                     # never leaves a half-written file
    manifest[key] = settings
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return arrays, False


def get_neighbours(name, k=K, seed=0, folder=None):
    """Top-k neighbours of every tile for one feature: loaded from cache/neighbours/ if still
    valid, otherwise computed and cached. This is the function the apps use.
      idx[i] = the k most similar other tiles to tile i, most similar first
      sim[i] = their similarity to tile i (bigger = more similar; see top_k_neighbours)
    Returns (idx, sim, loaded_from_cache)."""
    metric = ALL_FEATURES[name]["metric"]
    settings = {**feature_stamp(name), "metric": metric, "k": k, "seed": seed}

    def compute():
        idx, sim = top_k_neighbours(load_feature(name), metric, k=k, seed=seed, return_sims=True)
        return {"idx": idx, "sim": sim}

    arrays, cached = cached_or_compute(folder or NEIGHBOUR_DIR, f"{name}_k{k}_seed{seed}",
                                       settings, compute)
    return arrays["idx"], arrays["sim"], cached


# ---------------------------------------------------------------- 2D maps

# Settings for the 2D maps (explained in the README / report):
#   PCA   - linear projection onto the 2 directions of greatest variance; no knobs.
#   t-SNE - PCA to 50 numbers first (faster, less noise), perplexity 30 (roughly "how many
#           neighbours each point attends to"), started from the PCA layout for stability.
#   UMAP  - n_neighbors 15 (local detail vs global layout), min_dist 0.1 (how tightly points
#           pack), cosine metric like everywhere else. Library defaults.
MAP_SETTINGS = {
    "pca": {"n_components": 2},
    "tsne": {"pca_dims_first": 50, "perplexity": 30, "init": "pca", "learning_rate": "auto"},
    # compatibility_layout=True pins umap-learn 0.6's current layout method; a future release
    # changes the default and would otherwise silently give a different map.
    # Measured 10 Dec: with a fixed seed UMAP repeats exactly, EXCEPT on the very first run after
    # install (numba compiling its code fresh), which gave a different layout: only 29.5% of each
    # tile's 10 map-neighbours were shared, though class structure was the same (77.5% vs 76.7%
    # same-class map-neighbours). So the cached cache/maps/ file is the reference map.
    "umap": {"n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "compatibility_layout": True},
}


def compute_map(method, feats, seed=0):
    from sklearn.decomposition import PCA                # imported here: only the maps need it
    s = MAP_SETTINGS[method]
    if method == "pca":
        return PCA(n_components=2, random_state=seed).fit_transform(feats)
    if method == "tsne":
        from sklearn.manifold import TSNE
        reduced = PCA(n_components=s["pca_dims_first"], random_state=seed).fit_transform(feats)
        return TSNE(n_components=2, perplexity=s["perplexity"], init=s["init"],
                    learning_rate=s["learning_rate"], random_state=seed).fit_transform(reduced)
    if method == "umap":
        import umap
        return umap.UMAP(n_neighbors=s["n_neighbors"], min_dist=s["min_dist"], metric=s["metric"],
                         compatibility_layout=s["compatibility_layout"],
                         random_state=seed).fit_transform(feats)
    raise ValueError(f"unknown map method: {method}")


def get_map(method, name="clip", seed=0, folder=None):
    """2D coordinates (n x 2) of every tile: from cache/maps/ if still valid, else computed.
    Returns (xy, loaded_from_cache)."""
    settings = {**feature_stamp(name), "method": method, **MAP_SETTINGS[method], "seed": seed}
    arrays, cached = cached_or_compute(
        folder or MAP_DIR, f"{name}_{method}_seed{seed}", settings,
        lambda: {"xy": compute_map(method, load_feature(name), seed).astype(np.float32)})
    return arrays["xy"], cached


def plot_map_by_class(xy, labels, title, caption, path):
    """Ten small panels, one per class: that class in blue over all tiles in grey.
    (Ten colours in one scatter cannot be told apart reliably.)"""
    fig, axes = plt.subplots(2, 5, figsize=(15, 7.2), dpi=150)
    for c, ax in enumerate(axes.flat):
        mine = labels == c
        ax.scatter(xy[~mine, 0], xy[~mine, 1], s=0.3, c="#d4d4d4", linewidths=0, rasterized=True)
        ax.scatter(xy[mine, 0], xy[mine, 1], s=0.8, c=BLUE, linewidths=0, rasterized=True)
        ax.set_title(f"{CLASSES[c]} ({mine.sum():,} tiles)", fontsize=9, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
        for spine in ax.spines.values():
            spine.set_color("#e5e5e5")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.012, caption, fontsize=8, color="#666666", va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- outliers

def label_outliers(meta, labels, idx, sim, max_same=4):
    """Tiles with at most `max_same` of their k neighbours in their own class, i.e. whose
    neighbours are mostly another class. Possible label or boundary cases, to be LOOKED AT."""
    n, c = len(labels), len(CLASSES)
    counts = (labels[idx][:, :, None] == np.arange(c)).sum(axis=1)    # n x 10: neighbours per class
    same = counts[np.arange(n), labels]
    other = counts.copy()
    other[np.arange(n), labels] = -1                                  # ignore the tile's own class
    df = pd.DataFrame({"id": meta["id"], "index": meta["index"], "class": meta["class"],
                       "same_class_neighbours": same,
                       "top_other_class": [CLASSES[j] for j in other.argmax(axis=1)],
                       "top_other_count": other.max(axis=1),
                       "mean_neighbour_similarity": sim.mean(axis=1).round(4)})
    df = df[df["same_class_neighbours"] <= max_same]
    return df.sort_values(["same_class_neighbours", "top_other_count", "mean_neighbour_similarity"],
                          ascending=[True, False, False], kind="stable")


def isolated_tiles(meta, labels, idx, sim, n=200):
    """The n tiles whose MOST similar other tile is least similar: nothing looks much like them."""
    nearest = sim[:, 0]
    order = np.argsort(nearest, kind="stable")[:n]
    return pd.DataFrame({"id": meta["id"].to_numpy()[order], "index": order,
                         "class": meta["class"].to_numpy()[order],
                         "nearest_similarity": nearest[order].round(4),
                         "nearest_id": meta["id"].to_numpy()[idx[order, 0]],
                         "nearest_class": [CLASSES[labels[j]] for j in idx[order, 0]]})


def draw_neighbour_rows(meta, labels, queries, idx, sim, note, title, path, n_show=8, scale=2):
    """One row per query tile: the tile, then its n_show nearest neighbours with class and
    similarity. Blue border = same class as the query tile, orange = a different class."""
    tile = 64 * scale
    label_h, gap, margin, row_gap = 48, 20, 16, 10
    title_h = 30 + 15 * title.count("\n")          # one extra text line per line break in the title
    font = ImageFont.load_default(size=12)
    width = margin * 2 + tile * (n_show + 1) + gap + 4 * n_show
    canvas = Image.new("RGB", (width, title_h + len(queries) * (tile + label_h + row_gap)), "white")
    d = ImageDraw.Draw(canvas)
    d.text((margin, 8), title, fill=INK, font=font)
    for r, q in enumerate(queries):
        y, x = title_h + r * (tile + label_h + row_gap), margin
        items = [(q, None)] + list(zip(idx[q, :n_show], sim[q, :n_show]))
        for t, s in items:
            cls = labels[t]
            name = SHORT.get(CLASSES[cls], CLASSES[cls])
            if s is None:                                  # the query tile itself
                colour, lines = INK, [meta.loc[t, "id"], name, note(q)]
            else:
                colour, lines = (BLUE if cls == labels[q] else ORANGE), [name, f"sim {s:.2f}"]
            img = Image.fromarray(load_rgb(meta.loc[t, "path"])).resize((tile, tile), Image.NEAREST)
            d.rectangle([x - 3, y - 3, x + tile + 2, y + tile + 2], outline=colour, width=3)
            canvas.paste(img, (x, y))
            for i, line in enumerate(lines):
                d.text((x, y + tile + 4 + 14 * i), line, fill=INK, font=font)
            x += tile + (gap if s is None else 4)
    canvas.save(path)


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


FINDINGS_DIR = OUTPUT_DIR.parent / "findings"          # tracked by Git (outputs/ is not)
SORTING_CSV = FINDINGS_DIR / "outlier_sorting_100.csv"
VERDICTS = "mixed scene / look-alike class / dark uniform / looks mislabelled / unclear"


def make_sorting_sheets(meta, labels, odd, idx, sim, n=100, per_sheet=20, seed=1):
    """For Arnav's hand-sorting: n random outliers (seeded), drawn on numbered sheets, plus a CSV
    with empty 'verdict' and 'notes' columns. Never overwrites an existing CSV (it holds verdicts)."""
    if SORTING_CSV.exists():
        print(f"{SORTING_CSV.relative_to(OUTPUT_DIR.parent)} already exists - not overwriting "
              "(it may contain verdicts). Delete it by hand to regenerate.")
        return
    sample = odd.sample(n=min(n, len(odd)), random_state=seed).reset_index(drop=True)
    sample.insert(0, "number", np.arange(1, len(sample) + 1))
    sample.insert(1, "sheet", (sample["number"] - 1) // per_sheet + 1)
    number_of = dict(zip(sample["index"], sample["number"]))
    out_dir = OUTPUT_DIR / "sorting"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sheet, part in sample.groupby("sheet"):
        draw_neighbour_rows(
            meta, labels, part["index"].to_numpy(), idx, sim,
            lambda q: f"#{number_of[q]}  {(labels[idx[q]] == labels[q]).sum()}/{K} same",
            f"Outlier sorting sheet {sheet}/{sample['sheet'].max()}: tiles #{part['number'].min()}-"
            f"#{part['number'].max()} of {len(sample)} drawn at random (seed {seed}) from all {len(odd):,} "
            f"CLIP outliers. Blue = same class as the tile, orange = different.\nVerdict per tile: {VERDICTS}.",
            out_dir / f"sheet_{sheet}.png")
    columns = ["number", "sheet", "id", "index", "class", "same_class_neighbours", "top_other_class"]
    table = sample[columns].assign(verdict="", notes="")
    FINDINGS_DIR.mkdir(exist_ok=True)
    table.to_csv(SORTING_CSV, index=False)
    print(f"Sorting sheets: {out_dir.relative_to(OUTPUT_DIR.parent)}/sheet_1..{sample['sheet'].max()}.png; "
          f"CSV to fill in: {SORTING_CSV.relative_to(OUTPUT_DIR.parent)}")
    print("  sample by class:", sample["class"].value_counts().to_dict())


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Per-class quality, confusion and histogram experiments.")
    ap.add_argument("--skip-resolution", action="store_true", help="skip the histogram experiment")
    ap.add_argument("--skip-maps", action="store_true", help="skip the PCA / t-SNE / UMAP maps")
    ap.add_argument("--seed", type=int, default=0, help="seed for random tie-breaking and the maps")
    ap.add_argument("--sorting-sheets", action="store_true",
                    help="only make the 100-tile outlier sorting sheets + CSV (never overwrites the CSV)")
    args = ap.parse_args()

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()
    labels = meta["class_idx"].to_numpy()
    assert [CLASSES[i] for i in labels[[0, -1]]] == [meta["class"].iloc[0], meta["class"].iloc[-1]]

    if args.sorting_sheets:
        idx, sim, _ = get_neighbours("clip", seed=args.seed)
        make_sorting_sheets(meta, labels, label_outliers(meta, labels, idx, sim), idx, sim)
        return

    # 1. neighbours for every feature
    print(f"Top-{K} neighbours of all {len(meta):,} tiles, per feature:")
    nbrs, sims, matrices = {}, {}, {}
    for name in FEATURES:
        start = time.time()
        nbrs[name], sims[name], cached = get_neighbours(name, seed=args.seed)
        matrices[name] = neighbour_class_matrix(labels, nbrs[name])
        how = "loaded from cache" if cached else "computed and cached"
        print(f"  {name:12s} {same_class_share(labels, nbrs[name]):6.1%}   ({how}, {time.time() - start:.1f} s)")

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

    # 6. outliers from the CLIP neighbours
    idx, sim = nbrs["clip"], sims["clip"]
    odd = label_outliers(meta, labels, idx, sim)
    odd.to_csv(ANALYSIS_DIR / "outliers_neighbours_other_class.csv", index=False)
    print(f"\nTiles whose CLIP neighbours are mostly another class (<= 4 of {K} same class): "
          f"{len(odd):,} of {len(meta):,}")
    print("  by class:", odd["class"].value_counts().reindex(CLASSES, fill_value=0).to_dict())
    print("  with 0 same-class neighbours:", int((odd["same_class_neighbours"] == 0).sum()))
    shown = odd.groupby("class", sort=False).head(2)                  # top 2 per class
    shown = shown.iloc[np.argsort(shown["class"].map(CLASSES.index).to_numpy(), kind="stable")]
    same_count = dict(zip(odd["index"], odd["same_class_neighbours"]))
    draw_neighbour_rows(meta, labels, shown["index"].to_numpy(), idx, sim,
                        lambda q: f"{same_count[q]}/{K} same class",
                        "CLIP: tiles whose 10 nearest neighbours are mostly another class (top 2 per class). "
                        "Possible label or boundary cases - look before concluding. "
                        "Blue = same class as the tile, orange = different. Scores are relative.",
                        ANALYSIS_DIR / "outliers_neighbours_other_class.png")
    # The sheet above shows the most extreme cases (it favours dark, uniform tiles with very
    # similar neighbours). This one shows TYPICAL cases: 20 drawn at random (seeded) from all of them.
    typical = odd.sample(n=min(20, len(odd)), random_state=args.seed)
    typical = typical.iloc[np.argsort(typical["class"].map(CLASSES.index).to_numpy(), kind="stable")]
    draw_neighbour_rows(meta, labels, typical["index"].to_numpy(), idx, sim,
                        lambda q: f"{same_count[q]}/{K} same class",
                        f"CLIP: 20 tiles chosen at random (seed {args.seed}) from all {len(odd):,} whose 10 nearest "
                        "neighbours are mostly another class - typical cases. "
                        "Blue = same class as the tile, orange = different. Scores are relative.",
                        ANALYSIS_DIR / "outliers_neighbours_other_class_random.png")
    typical.to_csv(ANALYSIS_DIR / "outliers_neighbours_other_class_random.csv", index=False)

    iso = isolated_tiles(meta, labels, idx, sim)
    iso.to_csv(ANALYSIS_DIR / "outliers_isolated.csv", index=False)
    pct = np.percentile(sim[:, 0], [0, 1, 5, 50, 95, 100])
    print("\nCLIP similarity to each tile's nearest other tile, percentiles 0/1/5/50/95/100: "
          + " / ".join(f"{p:.3f}" for p in pct))
    print("  20 most isolated tiles by class:", iso.head(20)["class"].value_counts().to_dict())
    draw_neighbour_rows(meta, labels, iso["index"].to_numpy()[:20], idx, sim,
                        lambda q: f"nearest sim {sim[q, 0]:.2f}",
                        "CLIP: the 20 most isolated tiles (lowest similarity to their nearest other tile), "
                        "most isolated first. Blue = same class as the tile, orange = different. "
                        "Scores are relative, not probabilities.",
                        ANALYSIS_DIR / "outliers_isolated.png")

    # 7. 2D maps of the CLIP features
    if not args.skip_maps:
        from sklearn.decomposition import PCA
        var = PCA(n_components=2, random_state=args.seed).fit(load_feature("clip")).explained_variance_ratio_
        warning = ("A 2D picture of 512-number CLIP vectors: it suggests structure but does not prove it. "
                   "Confirm anything seen here by looking at the actual tiles.")
        about = {
            "pca": f"PCA: the 2 directions of greatest variance, keeping {var[0]:.1%} + {var[1]:.1%} "
                   "of the total variation; the rest is dropped.",
            "tsne": f"t-SNE (PCA to 50 numbers first, perplexity 30, seed {args.seed}): keeps local "
                    "neighbourhoods; cluster sizes and gaps between clusters are NOT meaningful.",
            "umap": f"UMAP (n_neighbors 15, min_dist 0.1, cosine, seed {args.seed}): keeps local "
                    "neighbourhoods and some global layout; distances between clusters are only roughly meaningful.",
        }
        names = {"pca": "PCA", "tsne": "t-SNE", "umap": "UMAP"}
        print()
        for method in ["pca", "tsne", "umap"]:
            start = time.time()
            xy, cached = get_map(method, seed=args.seed)
            plot_map_by_class(xy, labels, f"CLIP features, {names[method]} map: each panel shows one class "
                              "(blue) among all 27,000 tiles (grey)", about[method] + "\n" + warning,
                              ANALYSIS_DIR / f"map_clip_{method}.png")
            how = "loaded from cache" if cached else "computed and cached"
            print(f"Map {names[method]:5s}: {how} ({time.time() - start:.0f} s)")

    # 4. histogram resolution experiment
    if not args.skip_resolution:
        print("\nHistogram resolution experiment:")
        res = resolution_experiment(meta, labels, seed=args.seed)
        res.to_csv(ANALYSIS_DIR / "histogram_resolution.csv", index=False, float_format="%.4f")
        plot_resolution(res, ANALYSIS_DIR / "histogram_resolution.png")

    print(f"\nSaved tables and figures in {ANALYSIS_DIR.relative_to(ANALYSIS_DIR.parents[1])}/")


if __name__ == "__main__":
    main()
