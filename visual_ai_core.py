"""
visual_ai_core.py  -  the shared layer under all three front ends (native CLI, Gradio, Streamlit).

Front ends only draw controls and show results; everything they need comes from here:
    make_grid(...)       check the options, build the grid (grid_generator.py) and draw it
    draw(...)            draw a grid again, e.g. with the chosen tile and its neighbours outlined
    tile_at(...)         which tile is under a click at pixel (x, y) of the grid image
    resolve_tile(...)    'ES21560', 'es21560' or '21559' -> tile index 21559
    tile_details(...)    metadata of one tile
    neighbours(...)      the 10 most similar tiles: cached for single features, live for hybrid and the 100 km switch
NDVI, the 13-band feature and false colour need an optional 2 GB download (multispectral.py). Without it
they are left out of FEATURE_CHOICES and COLOUR_CHOICES, and everything else works.
Design like Coding Demos 05-07: one core module, thin front ends.
"""

import functools
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import grid_generator as gg
from config import CLASSES, FALSE_THUMBS_NPY, FEATURE_DIR, FEATURES, LOCATIONS_CSV, MS_FEATURES
from extract_features import read_manifest
from visual_analysis import get_neighbours


def _has_feature(name):
    return (FEATURE_DIR / f"{name}.npy").exists() and name in read_manifest()


EXTRA_FEATURES = [name for name in MS_FEATURES if _has_feature(name)]     # [] without the 13-band data
HAS_FALSE_COLOUR = FALSE_THUMBS_NPY.exists()
HAS_LOCATIONS = LOCATIONS_CSV.exists()
FEATURE_CHOICES = list(FEATURES) + EXTRA_FEATURES + ["hybrid"]
COLOUR_CHOICES = ["rgb", "false"] if HAS_FALSE_COLOUR else ["rgb"]
MS_COMPLETE = HAS_FALSE_COLOUR and len(EXTRA_FEATURES) == len(MS_FEATURES)
MS_NOTE = ("NDVI, the 13-band feature and false colour need the optional 13-band data (2 GB): "
           "follow the steps at the top of multispectral.py, then restart.")

# ---- plain names and one-line help, shared by both apps
FEATURE_LABELS = {"clip": "CLIP (learned)", "hist_concat": "Colour histogram", "hist_joint": "Joint colour histogram",
                  "avg_rgb": "Average colour", "lbp": "Texture (LBP)", "hog": "Edges (HOG)",
                  "veg_index": "Greenness (RGB only)", "ndvi_hist": "NDVI (near-infrared)",
                  "ms_stats": "13-band statistics", "hybrid": "Colour + CLIP mix"}
ORDERING_LABELS = {"query": "Most similar to a tile", "walk": "Similarity walk", "text": "Match a text",
                   "layout": "2D map", "original": "Dataset order", "random": "Random"}
ORDERING_HELP = {"query": "The query tile comes first, then the tiles most like it.",
                 "walk": "Start at the query tile and always step to the most similar unused tile.",
                 "text": "CLIP ranks the tiles by how well they match your words.",
                 "layout": "Each tile sits near its place on a 2D map of CLIP (the scan is not used).",
                 "original": "The order of the dataset, class by class.",
                 "random": "Shuffled with the seed below."}
SCAN_LABELS = {"raster": "Rows, left to right", "zigzag": "Zigzag", "spiral": "Spiral from the centre",
               "hilbert": "Hilbert curve"}
SUBSET_LABELS = {"stratified": "Same number per class", "random": "Random", "first": "First in the dataset",
                 "top": "Best matches from all 27,000"}
SHORT_CLASS = {"AnnualCrop": "Ann. crop", "HerbaceousVegetation": "Herb. veg.", "PermanentCrop": "Perm. crop",
               "SeaLake": "Sea/lake"}                     # for small labels; other classes keep their name
COLOUR_LABELS = {"rgb": "True colour", "false": "False colour"}
COLOUR_HELP = "False colour shows near-infrared as red: plants look red, water looks dark."
INTRO = ("27,000 satellite tiles of Europe in 10 land-use classes. Choose **which tile comes first** (the order) and "
         "**how the order fills the grid** (the scan), then click any tile to see what it resembles.")
INK, ACCENT, PANEL, LINE = "#1b2622", "#1f6b4f", "#f2f5f3", "#d5ddd9"      # the shared look (also .streamlit/config.toml)

FAR_KM = 100                                             # the "ignore nearby tiles" switch
SUBSETS = ["stratified", "random", "first", "top"]
LAYOUT_METHODS = ["umap", "pca"]
K = 10                                                   # neighbours shown for a chosen tile
SCORE_NOTE = "Similarity scores are relative (useful for ranking), not probabilities."
CHOSEN_COLOUR = (213, 94, 0)                             # vermillion: the chosen tile   (Okabe-Ito
NEIGHBOUR_COLOUR = (86, 180, 233)                        # sky blue: its neighbours       colour-blind safe)
PROJECT = Path(__file__).resolve().parent


class GridOptionError(ValueError):
    """A problem with the options, explained in one sentence the user can act on."""


# ---------------------------------------------------------------- small helpers

def check_feature(feature):
    if feature in MS_FEATURES and feature not in FEATURE_CHOICES:
        raise GridOptionError(f"feature {feature} is not available. {MS_NOTE}")
    if feature not in FEATURE_CHOICES:
        raise GridOptionError(f"unknown feature '{feature}'; choose from {', '.join(FEATURE_CHOICES)}")


def check_colours(colours):
    if colours == "false" and not HAS_FALSE_COLOUR:
        raise GridOptionError(f"false colour is not available. {MS_NOTE}")
    if colours not in ("rgb", "false"):
        raise GridOptionError(f"unknown colours '{colours}'; choose rgb or false")


def resolve_tile(value):
    """Turn 'ES21560', 'es21560' or '21559' into a tile index."""
    meta = gg._meta()
    v = str(value).strip()
    if v.isdigit():
        i = int(v)
        if 0 <= i < len(meta):
            return i
        raise GridOptionError(f"tile index {i} is out of range; use 0..{len(meta) - 1} or an id like ES21560")
    hit = np.flatnonzero(meta["id"].to_numpy() == v.upper())
    if len(hit) == 0:
        raise GridOptionError(f"'{value}' is not a known tile id; ids run "
                              f"{meta['id'].iloc[0]}..{meta['id'].iloc[-1]} (or give an index 0..{len(meta) - 1})")
    return int(meta["index"].iloc[hit[0]])


def include_query(subset, query):
    """Put the query tile into the subset WITHOUT changing its size: it replaces one tile of its own
    class (so a stratified subset stays balanced), or the last tile if its class is not in the subset.
    Returns (new subset, the tile that was replaced)."""
    cls = gg._meta()["class_idx"].to_numpy()
    same = subset[cls[subset] == cls[query]]
    swapped = int(same[0]) if len(same) else int(subset[-1])
    return np.sort(np.append(subset[subset != swapped], query)), swapped


def grid_shape(n, rows=None, cols=None):
    """Rows and columns: as given, or the smallest near-square grid that fits n tiles."""
    for name, v in (("rows", rows), ("cols", cols)):
        if v is not None and v < 1:
            raise GridOptionError(f"{name} must be at least 1")
    if rows is None and cols is None:
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
    elif rows is None:
        rows = math.ceil(n / cols)
    elif cols is None:
        cols = math.ceil(n / rows)
    if rows * cols < n:
        raise GridOptionError(f"{rows} x {cols} = {rows * cols} cells is too small for {n} tiles; "
                              f"add rows/cols or use fewer tiles")
    return rows, cols


# ---------------------------------------------------------------- the grid

@dataclass
class GridResult:
    grid: np.ndarray            # rows x cols tile indices (-1 = empty cell)
    image: object               # Pillow image of the grid (no text on the mosaic)
    summary: str                # one line describing what was built
    notes: list = field(default_factory=list)   # options that were ignored or adjusted
    classes_line: str = ""      # top mode: classes among the best tiles
    seconds: float = 0.0
    tile: int = 32
    gap: int = 1
    colours: str = "rgb"


def make_grid(n=None, subset="stratified", classes=None, seed=0, ordering="original", feature="clip",
              w=None, query=None, text=None, layout_method="umap", scan="raster", rows=None, cols=None,
              tile=32, gap=1, colours="rgb"):
    """Check the options, build the grid and draw it. Raises GridOptionError with one clear
    sentence if an option is wrong. `query` may be an id ('ES21560'), an index, or None.
    n defaults to 400 (in top mode with both rows and cols: rows x cols)."""
    start = time.time()
    notes = []
    top = subset == "top"
    text = text.strip() if isinstance(text, str) else text
    query_given = query is not None and str(query).strip() != ""

    # ---- check the options
    if subset not in SUBSETS:
        raise GridOptionError(f"unknown subset '{subset}'; choose from {', '.join(SUBSETS)}")
    if ordering not in gg.ORDERINGS:
        raise GridOptionError(f"unknown ordering '{ordering}'; choose from {', '.join(gg.ORDERINGS)}")
    if scan not in gg.SCANS:
        raise GridOptionError(f"unknown scan '{scan}'; choose from {', '.join(gg.SCANS)}")
    check_feature(feature)
    check_colours(colours)
    if layout_method not in LAYOUT_METHODS:
        raise GridOptionError(f"unknown layout method '{layout_method}'; choose umap or pca")
    if n is not None and n < 1:
        raise GridOptionError("n (number of tiles) must be at least 1")
    if tile < 4:
        raise GridOptionError("tile size must be at least 4 pixels")
    if gap < 0:
        raise GridOptionError("gap cannot be negative")
    if classes:
        unknown = [c for c in classes if c not in CLASSES]
        if unknown:
            raise GridOptionError(f"unknown class(es) {', '.join(unknown)}; choose from: {', '.join(CLASSES)}")
    classes = list(classes) if classes else None
    if w is not None and not 0 <= w <= 1:
        raise GridOptionError("w must be between 0 and 1 (1 = colour only, 0 = CLIP only)")
    if w is not None and feature != "hybrid":
        notes.append(f"w is ignored because the feature is {feature} (it only applies to hybrid)")
    w = 0.5 if w is None else w
    if top and ordering not in ("query", "text"):
        raise GridOptionError("subset 'top' ranks tiles by a query tile or a text, "
                              "so it needs ordering query or text")
    if ordering == "query" and not query_given:
        raise GridOptionError("ordering 'query' needs a query tile, e.g. ES21560")
    if ordering == "text" and not text:
        raise GridOptionError('ordering \'text\' needs some text, e.g. "a river"')
    if text and ordering != "text":
        notes.append("text is ignored (it only applies to ordering text)")
    if query_given and ordering not in ("query", "walk"):
        notes.append("query tile is ignored (it only applies to ordering query or walk)")
    if ordering in ("text", "layout", "original", "random") and feature != "clip":
        notes.append(f"feature is ignored by ordering {ordering}")
    if ordering == "layout" and scan != "raster":
        notes.append("scan is ignored by ordering layout (tiles are placed from the map)")
    q = resolve_tile(query) if query_given and ordering in ("query", "walk") else None

    if n is None:
        n = rows * cols if top and rows is not None and cols is not None else 400

    meta = gg._meta()
    if top:                                   # ---- the best n tiles over the whole dataset
        pool = int(meta["class"].isin(classes).sum()) if classes else len(meta)
        if n > pool:
            raise GridOptionError(f"n = {n} is more than the {pool} tiles available to rank")
        rows, cols = grid_shape(n, rows, cols)
        if rows * cols > n:
            notes.append(f"showing the best {n} tiles; {rows * cols - n} cells stay empty")
        grid, order, _ = gg.build_top_grid(rows, cols, scan, query=q if ordering == "query" else None,
                                           text=text if ordering == "text" else None,
                                           feature=feature, w=w, classes=classes, n=n)
        by = f'text "{text}"' if ordering == "text" else f"query {meta.loc[q, 'id']} ({feature})"
        summary = f"best {n} of {pool:,} tiles for {by}, scan {scan}, grid {rows} x {cols}"
        counts = meta.loc[order, "class"].value_counts()
        classes_line = "classes: " + ", ".join(f"{c} {k}" for c, k in counts.items())
    else:                                     # ---- a subset, then an ordering and a scan
        chosen = gg.select_subset(n, subset, seed, classes)
        if n > len(chosen):
            notes.append(f"only {len(chosen)} tiles available with these classes (asked for {n})")
        if q is not None and q not in chosen:
            chosen, swapped = include_query(chosen, q)
            notes.append(f"query tile {meta.loc[q, 'id']} was not in the subset, so it replaced "
                         f"{meta.loc[swapped, 'id']} ({meta.loc[swapped, 'class']}); still {len(chosen)} tiles")
        limit = {"walk": gg.MAX_WALK_TILES, "layout": gg.MAX_LAYOUT_TILES}.get(ordering)
        if limit and len(chosen) > limit:
            raise GridOptionError(f"ordering {ordering} is limited to {limit} tiles (it compares every "
                                  f"pair); use fewer tiles (got {len(chosen)})")
        rows, cols = grid_shape(len(chosen), rows, cols)
        grid = gg.build_grid(chosen, rows, cols, ordering=ordering, scan=scan, feature=feature, w=w,
                             query=q, start=q, text=text, seed=seed, layout_method=layout_method)
        how = f"map {layout_method}" if ordering == "layout" else f"scan {scan}"
        summary = (f"{len(chosen)} tiles ({subset}, seed {seed}), ordering {ordering}, {how}, "
                   f"grid {rows} x {cols}")
        classes_line = ""
    image = gg.render_grid(grid, tile=tile, gap=gap, colours=colours)
    return GridResult(grid, image, summary, notes, classes_line, time.time() - start, tile, gap, colours)


def draw(grid, tile=32, gap=1, chosen=None, neighbour_tiles=(), colours="rgb"):
    """Draw a grid; outline the chosen tile and any of its neighbours that are in the grid."""
    highlight = {int(t): NEIGHBOUR_COLOUR for t in neighbour_tiles}
    if chosen is not None:
        highlight[int(chosen)] = CHOSEN_COLOUR
    return gg.render_grid(grid, tile=tile, gap=gap, highlight=highlight or None,
                          border=max(2, tile // 12), colours=colours)


def tile_at(grid, x, y, tile=32, gap=1):
    """The tile under pixel (x, y) of an image drawn by render_grid, or None (gap, empty cell, outside)."""
    step = tile + gap
    x, y = int(x), int(y)
    if x < 0 or y < 0:
        return None
    r, c = y // step, x // step
    if r >= grid.shape[0] or c >= grid.shape[1] or x % step >= tile or y % step >= tile:
        return None
    t = int(grid[r, c])
    return t if t >= 0 else None


# ---------------------------------------------------------------- one tile and its neighbours

@functools.cache
def _places():
    """Latitude and longitude of every tile, and the same places as points on a ball (geography.py)."""
    from geography import load_locations, unit_vectors
    table = load_locations()
    return table, unit_vectors(table["lat"], table["lon"])


def distance_km(i):
    """Ground distance from tile i to every tile, in km."""
    from geography import EARTH_KM
    _, xyz = _places()
    return EARTH_KM * np.arccos(np.clip(xyz @ xyz[int(i)], -1, 1))


def tile_details(i):
    """Metadata of tile i as a plain dict."""
    row = gg._meta().loc[int(i)]
    details = {"id": row["id"], "index": int(row["index"]), "class": row["class"], "file": row["file"],
            "size": f"{row['width']} x {row['height']} px",
            "mean RGB": f"{row['mean_r']:.0f}, {row['mean_g']:.0f}, {row['mean_b']:.0f}",
            "brightness": round(float(row["brightness"]), 1), "contrast": round(float(row["contrast"]), 1)}
    if HAS_LOCATIONS:
        lat, lon = _places()[0].loc[int(i), ["lat", "lon"]]
        details["location"] = f"{abs(lat):.2f}° {'N' if lat >= 0 else 'S'}, {abs(lon):.2f}° {'E' if lon >= 0 else 'W'}"
    return details


@functools.cache
def _cached_neighbours(feature):
    idx, sim, _ = get_neighbours(feature)
    return idx, sim


def neighbours(i, feature="clip", w=0.5, k=K, far=False):
    """The k most similar tiles to tile i (not counting itself), most similar first, as a list of
    dicts (rank, index, id, class, same_class, similarity, km). Single features come from the
    neighbour cache (cache/neighbours/); hybrid is computed live (about 0.02 s against all tiles).
    far=True leaves out tiles within FAR_KM of tile i (the same-place effect, geography.py); also live.
    Similarity: cosine, or minus the euclidean distance for avg_rgb and ms_stats. Not probabilities."""
    i = int(i)
    check_feature(feature)
    if far and not HAS_LOCATIONS:
        raise GridOptionError("ignoring nearby tiles needs locations.csv")
    km = distance_km(i) if HAS_LOCATIONS else None
    if feature == "hybrid" or far:
        s = gg.similarity([i], np.arange(len(gg._meta())), feature, w)[0]
        s[i] = -np.inf
        if far:
            s[km < FAR_KM] = -np.inf
        idx = np.argsort(-s, kind="stable")[:k]
        sim = s[idx]
    else:
        all_idx, all_sim = _cached_neighbours(feature)
        idx, sim = all_idx[i][:k], all_sim[i][:k]
    meta = gg._meta()
    own = meta.loc[i, "class"]
    return [{"rank": r + 1, "index": int(t), "id": meta.loc[t, "id"], "class": meta.loc[t, "class"],
             "same_class": meta.loc[t, "class"] == own, "similarity": round(float(v), 4),
             "km": None if km is None else round(float(km[t]))}
            for r, (t, v) in enumerate(zip(idx, sim))]


def neighbour_caption(nb):
    """Short label under a neighbour's picture: rank, class, and ✗ if it is another class."""
    return f"{nb['rank']} {SHORT_CLASS.get(nb['class'], nb['class'])}{'' if nb['same_class'] else ' ✗'}"


def neighbour_table(nbs):
    """The neighbours as a Markdown table, used by both apps."""
    lines = ["| # | id | class | similarity | km away |", "|---|---|---|---|---|"]
    for nb in nbs:
        km = "?" if nb["km"] is None else f"{nb['km']:,}"
        lines.append(f"| {nb['rank']} | {nb['id']} | {nb['class']}{'' if nb['same_class'] else ' ✗'} "
                     f"| {nb['similarity']:.3f} | {km} |")
    return "\n".join(lines) + "\n\n✗ = different class from the chosen tile"


def tile_picture(i, size=192, colours="rgb"):
    """One tile enlarged (nearest-neighbour, so pixels stay sharp) for the detail panel."""
    return gg.tile_image(int(i), 64, colours).resize((size, size), resample=0)


def map_figures():
    """Paths of the cached map figures (made by visual_analysis.py), if they exist."""
    out = PROJECT / "outputs" / "analysis"
    return {m: out / f"map_clip_{m}.png" for m in ("umap", "tsne", "pca") if (out / f"map_clip_{m}.png").exists()}


def findings_text():
    """The confirmed findings shown in the apps' Findings tab (findings/findings.md)."""
    path = PROJECT / "findings" / "findings.md"
    return path.read_text() if path.exists() else "_findings/findings.md not found._"
