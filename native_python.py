"""
native_python.py  -  command-line front end for the grid generator (native Python deliverable).

It contains NO grid logic of its own: it reads the options, checks them, and calls
select_subset -> build_grid -> render_grid from grid_generator.py (the shared core, which the
Gradio and Streamlit apps also use).

Examples (from the project folder, with the virtual environment active):
    python native_python.py --help
    python native_python.py --ordering random --scan raster
    python native_python.py --ordering query --query ES21560 --scan spiral
    python native_python.py --ordering walk --feature hybrid --w 0.5 --query ES21560 --scan zigzag
    python native_python.py --ordering text --text "a river" --scan spiral
    python native_python.py --ordering layout --layout-method umap --n 900
    python native_python.py --subset top --ordering text --text "a forest" --rows 10 --cols 10 --scan spiral
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

import grid_generator as gg
from config import CLASSES, FEATURES

FEATURE_CHOICES = list(FEATURES) + ["hybrid"]
EXAMPLES = """examples:
  python native_python.py --ordering random --scan raster
  python native_python.py --ordering query --query ES21560 --scan spiral
  python native_python.py --ordering walk --feature hybrid --w 0.5 --query ES21560 --scan zigzag
  python native_python.py --ordering text --text "a river" --scan spiral
  python native_python.py --ordering layout --layout-method umap --n 900
  python native_python.py --subset top --ordering text --text "a forest" --rows 10 --cols 10 --scan spiral

Similarity scores are relative (useful for ranking), not probabilities."""


class FriendlyParser(argparse.ArgumentParser):
    """Print one clear line for a mistake (not the whole usage block), then exit with code 2."""

    def error(self, message):
        self.exit(2, f"error: {message}\n(run 'python native_python.py --help' to see all options)\n")


def build_parser():
    p = FriendlyParser(
        prog="native_python.py",
        description="Arrange EuroSAT tiles into a grid and save it as one image. "
                    "The ORDERING decides which tile is 1st, 2nd, ...; the SCAN decides which cell is "
                    "1st, 2nd, ... (Lecture 10). Tile k goes into cell k.",
        epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)

    s = p.add_argument_group("which tiles (subset)")
    s.add_argument("--n", type=int, default=None,
                   help="number of tiles (default 400; with --subset top and both --rows/--cols: rows x cols)")
    s.add_argument("--subset", choices=["stratified", "random", "first", "top"], default="stratified",
                   help="stratified = same number per class (default); random; first = dataset order; "
                        "top = the best tiles over ALL 27,000 for --query or --text (needs --ordering query or text)")
    s.add_argument("--classes", default=None,
                   help="only these classes, comma-separated, e.g. River,Highway (default: all 10)")
    s.add_argument("--seed", type=int, default=0, help="random seed for the subset and random order (default 0)")

    o = p.add_argument_group("order (which tile comes first)")
    o.add_argument("--ordering", choices=gg.ORDERINGS, default="original",
                   help="original | random | query (most similar to --query first) | walk (greedy "
                        "nearest-neighbour walk from --query) | text (most similar to --text, CLIP) | "
                        "layout (2D map snapped to the grid; ignores --scan). Default original")
    o.add_argument("--feature", choices=FEATURE_CHOICES, default="clip",
                   help="similarity used by query and walk (default clip); hybrid mixes colour "
                        "histogram and CLIP, see --w")
    o.add_argument("--w", type=float, default=None,
                   help="hybrid weight 0..1: 1 = colour only, 0 = CLIP only (default 0.5)")
    o.add_argument("--query", default=None,
                   help="query / start tile: an id like ES21560 or an index number 0..26999")
    o.add_argument("--text", default=None,
                   help='text for --ordering text, e.g. "a river" (sent to CLIP as '
                        f'"{gg.TEXT_TEMPLATE.format("...")}")')
    o.add_argument("--layout-method", choices=["umap", "pca"], default="umap",
                   help="map used by --ordering layout (default umap)")

    a = p.add_argument_group("arrangement")
    a.add_argument("--scan", choices=list(gg.SCANS), default="raster",
                   help="raster | zigzag (snake) | spiral (from the centre) | hilbert (default raster)")
    a.add_argument("--rows", type=int, default=None, help="grid rows (default: near-square grid that fits)")
    a.add_argument("--cols", type=int, default=None, help="grid columns (default: near-square grid that fits)")

    out = p.add_argument_group("output")
    out.add_argument("--tile", type=int, default=32, help="tile size in pixels (default 32)")
    out.add_argument("--gap", type=int, default=1, help="gap between tiles in pixels (default 1)")
    out.add_argument("--out", default=None,
                     help="output image .png/.jpg (default outputs/grids/cli_<ordering>_<scan>.png; layout: cli_layout_<method>.png)")
    return p


def resolve_tile(value, parser):
    """Turn 'ES21560' or '21559' into a tile index, or stop with a friendly message."""
    meta = gg._meta()
    v = value.strip()
    if v.isdigit():
        i = int(v)
        if 0 <= i < len(meta):
            return i
        parser.error(f"--query index {i} is out of range; use 0..{len(meta) - 1} or an id like ES21560")
    hit = np.flatnonzero(meta["id"].to_numpy() == v.upper())
    if len(hit) == 0:
        parser.error(f"--query '{value}' is not a known tile id; ids run "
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


def grid_shape(n, rows, cols, parser):
    """Rows and columns: as given, or the smallest near-square grid that fits n tiles."""
    for name, v in (("--rows", rows), ("--cols", cols)):
        if v is not None and v < 1:
            parser.error(f"{name} must be at least 1")
    if rows is None and cols is None:
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
    elif rows is None:
        rows = math.ceil(n / cols)
    elif cols is None:
        cols = math.ceil(n / rows)
    if rows * cols < n:
        parser.error(f"{rows} x {cols} = {rows * cols} cells is too small for {n} tiles; "
                     f"raise --rows/--cols or lower --n")
    return rows, cols


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    notes = []

    # ---- check the options (each problem gets one clear sentence, exit code 2)
    top = args.subset == "top"
    if args.n is not None and args.n < 1:
        parser.error("--n must be at least 1")
    if top and args.ordering not in ("query", "text"):
        parser.error("--subset top ranks tiles by --query or --text, so it needs --ordering query or text")
    if args.n is not None:
        n = args.n
    elif top and args.rows is not None and args.cols is not None:
        n = args.rows * args.cols
    else:
        n = 400
    if args.tile < 4:
        parser.error("--tile must be at least 4 pixels")
    if args.gap < 0:
        parser.error("--gap cannot be negative")
    classes = None
    if args.classes:
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
        unknown = [c for c in classes if c not in CLASSES]
        if unknown:
            parser.error(f"unknown class(es) {', '.join(unknown)}; choose from: {', '.join(CLASSES)}")
    if args.w is not None and not 0 <= args.w <= 1:
        parser.error("--w must be between 0 and 1 (1 = colour only, 0 = CLIP only)")
    if args.w is not None and args.feature != "hybrid":
        notes.append(f"--w is ignored because --feature is {args.feature} (it only applies to hybrid)")
    w = 0.5 if args.w is None else args.w
    if args.ordering == "query" and args.query is None:
        parser.error("--ordering query needs a query tile, e.g. --query ES21560")
    if args.ordering == "text" and not (args.text and args.text.strip()):
        parser.error('--ordering text needs some text, e.g. --text "a river"')
    if args.text and args.ordering != "text":
        notes.append("--text is ignored (it only applies to --ordering text)")
    if args.query is not None and args.ordering not in ("query", "walk"):
        notes.append("--query is ignored (it only applies to --ordering query or walk)")
    if args.ordering in ("text", "layout", "original", "random") and args.feature != "clip":
        notes.append(f"--feature is ignored by --ordering {args.ordering}")
    if args.ordering == "layout" and args.scan != "raster":
        notes.append("--scan is ignored by --ordering layout (tiles are placed from the map)")
    arrangement = args.layout_method if args.ordering == "layout" else args.scan
    name = f"cli_top_{args.ordering}" if top else f"cli_{args.ordering}"
    out = Path(args.out) if args.out else gg.GRID_DIR / f"{name}_{arrangement}.png"
    if out.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        parser.error(f"--out must end in .png or .jpg (got '{out.name}')")

    query = resolve_tile(args.query, parser) if args.query is not None else None
    if top:
        return run_top(args, parser, notes, query, n, classes, w, out)

    # ---- the subset (+ the query tile, so it can sit first / be the walk's start)
    subset = gg.select_subset(n, args.subset, args.seed, classes)
    if n > len(subset):
        notes.append(f"only {len(subset)} tiles available with these classes (asked for {n})")
    if query is not None and args.ordering in ("query", "walk") and query not in subset:
        subset, swapped = include_query(subset, query)
        meta = gg._meta()
        notes.append(f"query tile {meta.loc[query, 'id']} was not in the subset, so it replaced "
                     f"{meta.loc[swapped, 'id']} ({meta.loc[swapped, 'class']}); still {len(subset)} tiles")
    limit = {"walk": gg.MAX_WALK_TILES, "layout": gg.MAX_LAYOUT_TILES}.get(args.ordering)
    if limit and len(subset) > limit:
        parser.error(f"--ordering {args.ordering} is limited to {limit} tiles (it compares every pair); "
                     f"lower --n (got {len(subset)})")
    rows, cols = grid_shape(len(subset), args.rows, args.cols, parser)

    # ---- build, draw, save (all logic lives in grid_generator.py)
    for note in notes:
        print(f"note: {note}")
    start = time.time()
    grid = gg.build_grid(subset, rows, cols, ordering=args.ordering, scan=args.scan,
                         feature=args.feature, w=w, query=query, start=query, text=args.text,
                         seed=args.seed, layout_method=args.layout_method)
    image = gg.render_grid(grid, tile=args.tile, gap=args.gap)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    print(f"{len(subset)} tiles ({args.subset}, seed {args.seed}), ordering {args.ordering}, "
          f"{'map ' + args.layout_method if args.ordering == 'layout' else 'scan ' + args.scan}, grid {rows} x {cols} -> {out} ({image.size[0]} x {image.size[1]} px, "
          f"{time.time() - start:.1f} s)")
    return 0


def run_top(args, parser, notes, query, n, classes, w, out):
    """--subset top: the n best tiles over the whole dataset (or over --classes), in rank order
    along the scan. All ranking happens in grid_generator.select_top / build_top_grid."""
    meta = gg._meta()
    pool = int(meta["class"].isin(classes).sum()) if classes else len(meta)
    if n > pool:
        parser.error(f"--n {n} is more than the {pool} tiles available to rank")
    rows, cols = grid_shape(n, args.rows, args.cols, parser)
    if rows * cols > n:
        notes.append(f"showing the best {n} tiles; {rows * cols - n} cells stay empty")
    for note in notes:
        print(f"note: {note}")
    start = time.time()
    grid, order, _ = gg.build_top_grid(rows, cols, args.scan,
                                       query=query if args.ordering == "query" else None,
                                       text=args.text if args.ordering == "text" else None,
                                       feature=args.feature, w=w, classes=classes, n=n)
    image = gg.render_grid(grid, tile=args.tile, gap=args.gap)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    by = f'text "{args.text}"' if args.ordering == "text" else f"query {meta.loc[query, 'id']} ({args.feature})"
    counts = meta.loc[order, "class"].value_counts()
    print(f"best {n} of {pool:,} tiles for {by}, scan {args.scan}, grid {rows} x {cols} -> {out} "
          f"({image.size[0]} x {image.size[1]} px, {time.time() - start:.1f} s)")
    print("classes: " + ", ".join(f"{c} {k}" for c, k in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
