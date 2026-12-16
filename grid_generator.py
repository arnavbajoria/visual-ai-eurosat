"""
grid_generator.py  -  Step 4: arrange tiles into grids.

"Similarity determines the order. Scanning patterns determine the arrangement." (Lecture 10)
So a grid is made from two independent choices:
  ORDERING - which tile is 1st, 2nd, 3rd ...   original, random, query, walk, text
  SCAN     - which grid cell is 1st, 2nd, ...  raster, zigzag, spiral, hilbert
The k-th tile of the ordering goes into the k-th cell of the scan.
The 2D-layout grid is the exception: it places tiles straight from their position on a
UMAP/PCA map (idea: RasterFairy, as in Coding Demo 06).

Everything here is a plain function, so the native CLI, Gradio and Streamlit apps share it.
Main entry point: build_grid(...) -> a rows x cols array of tile indices (-1 = empty cell),
then render_grid(...) -> one Pillow image.

Usage (from the project folder, with the virtual environment active):
    python grid_generator.py          # writes example grids to outputs/grids/
"""

import argparse
import functools

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.distance import cdist

from config import ALL_FEATURES, CLASSES, FALSE_THUMBS_NPY, OUTPUT_DIR, THUMBS_NPY
from extract_features import load_feature, load_metadata, load_rgb

GRID_DIR = OUTPUT_DIR / "grids"
MAX_LAYOUT_TILES = 2500          # linear_sum_assignment on n x n costs; keep n small
MAX_WALK_TILES = 2500            # the walk needs an n x n similarity table (2,500^2 = 6.25 M values)
HYBRID_HIST = "hist_concat"      # colour histogram used in the hybrid (Demo 07 style)
TEXT_TEMPLATE = "a satellite photo of {}"   # text queries are wrapped like this before CLIP sees them


# ---------------------------------------------------------------- cached data (loaded once)

@functools.cache
def _meta():
    return load_metadata()


@functools.cache
def _features(name):
    return load_feature(name)


@functools.cache
def _thumbs():
    # 27000 x 32 x 32 x 3, row i = tile i. mmap_mode: read a tile from disk when it is needed,
    # instead of holding the whole 79 MB file in memory
    return np.load(THUMBS_NPY, mmap_mode="r")


@functools.cache
def _false_thumbs():
    return np.load(FALSE_THUMBS_NPY, mmap_mode="r")       # false colour; made by multispectral.py


# ---------------------------------------------------------------- subsets

def select_subset(n=400, mode="stratified", seed=0, classes=None):
    """Choose which tiles to arrange (walks and layouts compare every pair, so not all 27,000).
      stratified: the same number from each class, chosen at random (seeded)
      random:     n tiles at random (seeded)
      first:      the first n tiles in dataset order
    classes: optional list of class names to choose from. Returns tile indices, sorted."""
    meta = _meta()
    pool = meta["index"].to_numpy()
    if classes:
        unknown = set(classes) - set(CLASSES)
        if unknown:
            raise ValueError(f"unknown classes: {sorted(unknown)}")
        pool = pool[meta["class"].isin(classes).to_numpy()]
    n = min(n, len(pool))
    rng = np.random.default_rng(seed)
    if mode == "first":
        chosen = pool[:n]
    elif mode == "random":
        chosen = rng.choice(pool, n, replace=False)
    elif mode == "stratified":
        cls = meta["class_idx"].to_numpy()[pool]
        groups = [pool[cls == c] for c in np.unique(cls)]
        per, extra = divmod(n, len(groups))
        chosen = np.concatenate([rng.choice(g, min(len(g), per + (i < extra)), replace=False)
                                 for i, g in enumerate(groups)])
    else:
        raise ValueError(f"unknown subset mode: {mode}")
    return np.sort(chosen)


# ---------------------------------------------------------------- similarity

def zscore(s, rows, cols):
    """Standardise a similarity table: subtract its mean and divide by its standard deviation,
    ignoring each tile's similarity with itself. Afterwards every table has mean 0 and spread 1."""
    keep = np.asarray(rows)[:, None] != np.asarray(cols)[None, :]
    values = s[keep]
    if values.size == 0 or values.std() == 0:
        return np.zeros_like(s)
    return (s - values.mean()) / values.std()


def similarity(rows, cols, feature="clip", w=0.5):
    """Similarity between tiles `rows` and tiles `cols`, shape (len(rows), len(cols)); bigger = more similar.
      cosine features: dot product of unit-length vectors = cosine similarity
      avg_rgb, ms_stats: minus the straight-line (euclidean) distance
      "hybrid":        w * z(colour-histogram cosine) + (1 - w) * z(CLIP cosine)   (idea: Coding Demo 07)
    The hybrid z-scores each similarity over the tiles being compared before mixing. Raw CLIP
    cosines sit in a narrow high range while histogram cosines spread much wider, so without this
    w = 0.5 would not mean equal influence. z-scoring keeps each feature's ORDER of tiles unchanged."""
    rows, cols = np.asarray(rows), np.asarray(cols)
    if feature == "hybrid":
        if not 0 <= w <= 1:
            raise ValueError("w must be between 0 and 1")
        return (w * zscore(similarity(rows, cols, HYBRID_HIST), rows, cols)
                + (1 - w) * zscore(similarity(rows, cols, "clip"), rows, cols))
    f = _features(feature)
    a, b = f[rows].astype(np.float64), f[cols].astype(np.float64)
    if ALL_FEATURES[feature]["metric"] == "cosine":
        return a @ b.T
    distance = cdist(a, b)     # one number per pair: 50 MB for 2,500 x 2,500 tiles, whatever the feature size
    return np.negative(distance, out=distance)            # flip the sign in place, without a second copy


@functools.cache
def _clip_model():
    from extract_features import load_clip
    return load_clip("auto")                              # (model, preprocess, tokenizer, device)


def text_embedding(text):
    """CLIP embedding of a piece of text, unit length, in the same space as the tile embeddings."""
    import torch
    model, _, tokenizer, device = _clip_model()
    with torch.inference_mode():
        t = model.encode_text(tokenizer([text]).to(device)).float()
    return (t / t.norm(dim=-1, keepdim=True)).cpu().numpy()[0].astype(np.float64)


# ---------------------------------------------------------------- orderings (which tile is 1st, 2nd, ...)

def order_original(subset):
    """Dataset order (sorted by id, so classes come in blocks)."""
    return np.sort(np.asarray(subset))


def order_random(subset, seed=0):
    return np.random.default_rng(seed).permutation(np.asarray(subset))


def order_by_query(subset, query, feature="clip", w=0.5):
    """Most similar to the query tile first (Demos 04/05). If the query is in the subset it comes first."""
    subset = np.asarray(subset)
    s = similarity([query], subset, feature, w)[0]
    s[subset == query] = np.inf
    return subset[np.argsort(-s, kind="stable")]


def order_greedy_walk(subset, start=None, feature="clip", w=0.5):
    """Greedy nearest-neighbour walk (Demo 07): begin at `start` (default: the first tile of the
    subset), then repeatedly step to the most similar tile not used yet."""
    subset = np.asarray(subset)
    m = len(subset)
    if m > MAX_WALK_TILES:
        raise ValueError(f"greedy walk is limited to {MAX_WALK_TILES} tiles (got {m})")
    pos = 0
    if start is not None:
        where = np.flatnonzero(subset == start)
        if len(where) == 0:
            raise ValueError(f"start tile {start} is not in the subset")
        pos = int(where[0])
    s = similarity(subset, subset, feature, w)
    used = np.zeros(m, dtype=bool)
    path = [pos]
    used[pos] = True
    for _ in range(m - 1):
        row = np.where(used, -np.inf, s[path[-1]])
        nxt = int(np.argmax(row))
        path.append(nxt)
        used[nxt] = True
    return subset[path]


def order_by_text(subset, text, template=TEXT_TEMPLATE):
    """Most similar to a CLIP text embedding first (Demo 06). The text is wrapped in `template`
    (default "a satellite photo of {}") before CLIP sees it. Scores are relative, not probabilities."""
    subset = np.asarray(subset)
    s = _features("clip")[subset].astype(np.float64) @ text_embedding(template.format(text))
    return subset[np.argsort(-s, kind="stable")]


def select_top(n, query=None, text=None, feature="clip", w=0.5, classes=None, template=TEXT_TEMPLATE):
    """Top-N over the WHOLE dataset: rank every tile (or every tile of `classes`) by similarity to a
    query tile or to a text, and return the n best, best first, with their scores.
    Give exactly one of `query` (tile index; uses `feature`) or `text` (always CLIP).
    The query tile itself, if in the pool, comes first. Scores are relative, not probabilities."""
    if (query is None) == (not text):
        raise ValueError("give exactly one of query or text")
    meta = _meta()
    pool = np.arange(len(meta))
    if classes:
        pool = pool[meta["class"].isin(classes).to_numpy()]
    if n < 1 or n > len(pool):
        raise ValueError(f"n must be between 1 and {len(pool)} (got {n})")
    if text:
        scores = _features("clip")[pool].astype(np.float64) @ text_embedding(template.format(text))
    else:
        scores = similarity([query], pool, feature, w)[0]
        scores[pool == query] = np.inf                    # the query tile always ranks first
    best = np.argsort(-scores, kind="stable")[:n]
    return pool[best], scores[best]


def build_top_grid(rows, cols, scan="raster", query=None, text=None, feature="clip", w=0.5, classes=None,
                   n=None):
    """Grid of the n best tiles (default rows*cols) over the whole dataset, placed in rank order along `scan`.
    The order is the ranking over ALL tiles (not re-ranked inside the chosen ones, which would
    change for 'hybrid' because it z-scores over the tiles it compares). Returns (grid, order, scores)."""
    order, scores = select_top(rows * cols if n is None else n, query, text, feature, w, classes)
    return arrange(order, rows, cols, scan), order, scores


def step_similarity(order, feature):
    """Average similarity between consecutive tiles of an ordering (how smooth a walk is)."""
    f = _features(feature)[np.asarray(order)].astype(np.float64)
    return float((f[:-1] * f[1:]).sum(axis=1).mean())


# ---------------------------------------------------------------- scans (which cell is 1st, 2nd, ...)

def scan_raster(rows, cols):
    """Row by row, left to right."""
    return [(r, c) for r in range(rows) for c in range(cols)]


def scan_zigzag(rows, cols):
    """Row by row, alternating direction (a 'snake'), so every step moves to a neighbouring cell."""
    return [(r, c if r % 2 == 0 else cols - 1 - c) for r in range(rows) for c in range(cols)]


def scan_spiral(rows, cols):
    """Spiral from the centre outward, built the way Coding Demos 03-05 do it: walk INWARD along
    the outer edge (right along the top, down the right side, left along the bottom, up the left
    side, then the next ring in), and finally reverse the list. Every step moves to a neighbouring
    cell on any grid shape. The start is the innermost cell: the centre on square grids; on a long
    thin grid it is one end of the middle row's remaining segment."""
    top, bottom, left, right = 0, rows - 1, 0, cols - 1
    inward = []
    while top <= bottom and left <= right:
        inward += [(top, c) for c in range(left, right + 1)]                 # along the top
        top += 1
        inward += [(r, right) for r in range(top, bottom + 1)]               # down the right
        right -= 1
        if top <= bottom:
            inward += [(bottom, c) for c in range(right, left - 1, -1)]      # back along the bottom
            bottom -= 1
        if left <= right:
            inward += [(r, left) for r in range(bottom, top - 1, -1)]        # up the left
            left += 1
    return inward[::-1]                                                      # centre first


def _hilbert_d2xy(n, d):
    """Position (x, y) of step d along a Hilbert curve on an n x n grid, n a power of two
    (the standard iterative conversion)."""
    x = y = 0
    s, t = 1, d
    while s < n:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        if ry == 0:                                       # rotate / flip the quadrant
            if rx == 1:
                x, y = s - 1 - x, s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        t //= 4
        s *= 2
    return x, y


def scan_hilbert(rows, cols):
    """Hilbert curve for any rows x cols (Demo 07's approach): draw the curve on the smallest
    power-of-two square that covers the grid and keep only the cells inside the grid.
    On a power-of-two square every step moves to a neighbouring cell; after clipping, the
    curve jumps where it leaves the grid and comes back."""
    n = 1
    while n < max(rows, cols):
        n *= 2
    out = []
    for d in range(n * n):
        x, y = _hilbert_d2xy(n, d)
        if y < rows and x < cols:
            out.append((y, x))
    return out


SCANS = {"raster": scan_raster, "zigzag": scan_zigzag, "spiral": scan_spiral, "hilbert": scan_hilbert}
ORDERINGS = ["original", "random", "query", "walk", "text", "layout"]


def arrange(order, rows, cols, scan="raster"):
    """Put the k-th tile of `order` into the k-th cell of the scan.
    Returns a rows x cols array of tile indices; -1 marks an empty cell."""
    order = np.asarray(order)
    if len(order) > rows * cols:
        raise ValueError(f"{len(order)} tiles do not fit in {rows} x {cols} = {rows * cols} cells")
    grid = np.full((rows, cols), -1, dtype=np.int64)
    for (r, c), t in zip(SCANS[scan](rows, cols), order):
        grid[r, c] = t
    return grid


# ---------------------------------------------------------------- 2D layout grid

def layout_grid(subset, rows, cols, method="umap"):
    """2D-layout grid: start from each tile's position on the 2D map of the CLIP features
    (visual_analysis.get_map: UMAP or PCA of all 27,000 tiles), scale the positions to the grid,
    then give every tile its own cell so that the total squared distance moved is as small as
    possible (scipy linear_sum_assignment, the 'Hungarian method').
    Idea credit: RasterFairy (Mario Klingemann), used in Coding Demo 06."""
    from scipy.optimize import linear_sum_assignment
    from visual_analysis import get_map

    subset = np.asarray(subset)
    m = len(subset)
    if m > MAX_LAYOUT_TILES:
        raise ValueError(f"layout grid is limited to {MAX_LAYOUT_TILES} tiles (got {m})")
    if m > rows * cols:
        raise ValueError(f"{m} tiles do not fit in {rows} x {cols} = {rows * cols} cells")
    xy = get_map(method)[0][subset].astype(np.float64)
    xy = (xy - xy.min(axis=0)) / np.maximum(xy.max(axis=0) - xy.min(axis=0), 1e-12)  # to 0..1
    xy[:, 1] = 1 - xy[:, 1]                               # map 'up' = grid row 0, like the scatter plots
    col_c, row_c = np.meshgrid((np.arange(cols) + 0.5) / cols, (np.arange(rows) + 0.5) / rows)
    centres = np.column_stack([col_c.ravel(), row_c.ravel()])           # cell centres, also 0..1
    cost = ((xy[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)    # tiles x cells
    tile_pos, cell_pos = linear_sum_assignment(cost)
    grid = np.full(rows * cols, -1, dtype=np.int64)
    grid[cell_pos] = subset[tile_pos]
    return grid.reshape(rows, cols)


# ---------------------------------------------------------------- one entry point

def build_grid(subset, rows, cols, ordering="original", scan="raster", feature="clip", w=0.5,
               query=None, start=None, text=None, seed=0, layout_method="umap"):
    """Arrange `subset` into a rows x cols grid. Used by the CLI and both apps."""
    if ordering == "layout":
        return layout_grid(subset, rows, cols, layout_method)
    if ordering == "original":
        order = order_original(subset)
    elif ordering == "random":
        order = order_random(subset, seed)
    elif ordering == "query":
        if query is None:
            raise ValueError("ordering 'query' needs a query tile")
        order = order_by_query(subset, query, feature, w)
    elif ordering == "walk":
        order = order_greedy_walk(subset, start, feature, w)
    elif ordering == "text":
        if not text:
            raise ValueError("ordering 'text' needs some text")
        order = order_by_text(subset, text)
    else:
        raise ValueError(f"unknown ordering: {ordering}")
    return arrange(order, rows, cols, scan)


# ---------------------------------------------------------------- drawing

def false_colour_64(t):
    """One tile in false colour (near-infrared, red, green shown as red, green, blue) at 64 px, from
    its 13-band file; if that file has been deleted, the cached 32 px thumbnail enlarged."""
    import multispectral as ms
    path = ms.ms_path(_meta().loc[t])
    if path.exists():
        return Image.fromarray(ms.false_colour(ms.read_tile(path)[0]))
    return Image.fromarray(np.array(_false_thumbs()[t])).resize((64, 64), Image.NEAREST)


def tile_image(t, size=32, colours="rgb"):
    """One tile as a Pillow image: the cached 32 px thumbnail, or the 64 px original resized.
    colours: "rgb" (as the eye sees it) or "false" (needs the optional 13-band data)."""
    if size == 32:
        return Image.fromarray(np.array((_false_thumbs() if colours == "false" else _thumbs())[t]))
    img = false_colour_64(t) if colours == "false" else Image.fromarray(load_rgb(_meta().loc[t, "path"]))
    if size == 64:
        return img
    return img.resize((size, size), Image.NEAREST if size > 64 else Image.LANCZOS)


def render_grid(grid, tile=32, gap=1, background=(255, 255, 255), highlight=None, border=2,
                colours="rgb"):
    """Draw a grid of tile indices as ONE Pillow canvas, with no text (Demo 06 rule for mosaics).
    highlight: optional {tile_index: (r, g, b)} - those tiles get a coloured border (for the apps).
    colours: "rgb" or "false"; only the pictures change, never the arrangement."""
    rows, cols = grid.shape
    step = tile + gap
    canvas = Image.new("RGB", (cols * step - gap, rows * step - gap), background)
    draw = ImageDraw.Draw(canvas)
    for (r, c), t in np.ndenumerate(grid):
        if t < 0:
            continue
        x, y = c * step, r * step
        canvas.paste(tile_image(int(t), tile, colours), (x, y))
        if highlight and int(t) in highlight:
            draw.rectangle([x, y, x + tile - 1, y + tile - 1], outline=highlight[int(t)], width=border)
    return canvas


def render_scan_diagram(rows=4, cols=4, cell=44):
    """Small teaching figure (Demo 05 style): for each scan, the visiting order 1..rows*cols
    written in the cells and the path drawn through them. Numbers are fine on small teaching grids."""
    font = ImageFont.load_default(size=max(10, cell // 3))
    title_font = ImageFont.load_default(size=14)
    pad, title_h = 16, 24
    panel_w, panel_h = cols * cell, rows * cell + title_h
    canvas = Image.new("RGB", (pad + len(SCANS) * (panel_w + pad), panel_h + 2 * pad), "white")
    d = ImageDraw.Draw(canvas)
    for p, (name, fn) in enumerate(SCANS.items()):
        x0, y0 = pad + p * (panel_w + pad), pad + title_h
        d.text((x0, pad), f"{name} ({rows}x{cols})", fill="#191919", font=title_font)
        for r in range(rows):
            for c in range(cols):
                d.rectangle([x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell, y0 + (r + 1) * cell],
                            outline="#cccccc")
        cells = fn(rows, cols)
        centres = [(x0 + c * cell + cell // 2, y0 + r * cell + cell // 2) for r, c in cells]
        d.line(centres, fill="#84b9f3", width=3)
        for k, (cx, cy) in enumerate(centres, start=1):
            d.text((cx, cy), str(k), fill="#191919", font=font, anchor="mm")
        d.ellipse([centres[0][0] - 5, centres[0][1] - 5, centres[0][0] + 5, centres[0][1] + 5],
                  outline="#f47230", width=2)                 # marks step 1
    return canvas


# ---------------------------------------------------------------- examples

def main():
    ap = argparse.ArgumentParser(description="Write example grids to outputs/grids/.")
    ap.add_argument("--n", type=int, default=400, help="tiles in the subset")
    ap.add_argument("--rows", type=int, default=20)
    ap.add_argument("--cols", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    GRID_DIR.mkdir(parents=True, exist_ok=True)
    meta = _meta()
    subset = select_subset(args.n, "stratified", args.seed)
    river = subset[meta["class"].to_numpy()[subset] == "River"]
    query = int(river[0]) if len(river) else int(subset[0])
    print(f"Subset: {len(subset)} tiles (stratified, seed {args.seed}); grid {args.rows} x {args.cols}; "
          f"query tile {meta.loc[query, 'id']} ({meta.loc[query, 'class']})")

    examples = {
        "original_raster": dict(ordering="original", scan="raster"),
        "random_raster": dict(ordering="random", scan="raster"),
        "query_clip_spiral": dict(ordering="query", scan="spiral", feature="clip", query=query),
        "layout_umap": dict(ordering="layout", layout_method="umap"),
        "layout_pca": dict(ordering="layout", layout_method="pca"),
        "walk_clip_zigzag": dict(ordering="walk", scan="zigzag", feature="clip", start=query),
        "text_a-river_spiral": dict(ordering="text", scan="spiral", text="a river"),
    }
    for w in [0, 0.25, 0.5, 0.75, 1]:                      # the hybrid weight sweep
        examples[f"walk_hybrid_w{w}_zigzag"] = dict(ordering="walk", scan="zigzag", feature="hybrid",
                                                    w=w, start=query)
    for name, kwargs in examples.items():
        grid = build_grid(subset, args.rows, args.cols, seed=args.seed, **kwargs)
        render_grid(grid).save(GRID_DIR / f"{name}_{args.rows}x{args.cols}.png")
        print(f"  saved {name}_{args.rows}x{args.cols}.png")

    # What the hybrid weight does to the walk, in numbers (w = 1: colour only, w = 0: CLIP only)
    labels = meta["class_idx"].to_numpy()
    print(f"\nHybrid walk from {meta.loc[query, 'id']}: per step, share staying in the same class, "
          f"mean CLIP cosine, mean {HYBRID_HIST} cosine")
    for w in [0, 0.25, 0.5, 0.75, 1]:
        order = order_greedy_walk(subset, query, "hybrid", w)
        same = (labels[order[1:]] == labels[order[:-1]]).mean()
        print(f"  w = {w:<4}  same class {same:6.1%}   CLIP {step_similarity(order, 'clip'):.3f}   "
              f"colour {step_similarity(order, HYBRID_HIST):.3f}")
    for r, c in [(4, 4), (6, 9)]:
        render_scan_diagram(r, c).save(GRID_DIR / f"scans_{r}x{c}.png")
        print(f"  saved scans_{r}x{c}.png")


if __name__ == "__main__":
    main()
