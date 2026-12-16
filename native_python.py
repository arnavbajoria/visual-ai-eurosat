"""
native_python.py  -  command-line front end for the grid generator (native Python deliverable).

It contains NO grid logic of its own: it reads the options and calls visual_ai_core.make_grid,
which checks them and runs grid_generator.py (select_subset / build_grid / render_grid). The Gradio
and Streamlit apps call the same function, so all three front ends behave the same way.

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
import sys
from pathlib import Path

import grid_generator as gg
import visual_ai_core as core
from config import ALL_FEATURES

FEATURE_CHOICES = [*ALL_FEATURES, "hybrid"]      # the core explains if one needs the optional data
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
                        "histogram and CLIP, see --w; ndvi_hist and ms_stats need the optional 13-band data")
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
    out.add_argument("--colours", choices=["rgb", "false"], default="rgb",
                     help="false = near-infrared, red, green shown as red, green, blue, so plants look red "
                          "(needs the optional 13-band data; default rgb)")
    out.add_argument("--out", default=None,
                     help="output image .png/.jpg (default outputs/grids/cli_<ordering>_<scan>.png; layout: cli_layout_<method>.png)")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    classes = [c.strip() for c in args.classes.split(",") if c.strip()] if args.classes else None

    # the output file is the only option the core does not know about
    arrangement = args.layout_method if args.ordering == "layout" else args.scan
    name = f"cli_top_{args.ordering}" if args.subset == "top" else f"cli_{args.ordering}"
    out = Path(args.out) if args.out else gg.GRID_DIR / f"{name}_{arrangement}.png"
    if out.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        parser.error(f"--out must end in .png or .jpg (got '{out.name}')")

    # all checks, building and drawing happen in visual_ai_core.make_grid (shared with the apps)
    try:
        result = core.make_grid(n=args.n, subset=args.subset, classes=classes, seed=args.seed,
                                ordering=args.ordering, feature=args.feature, w=args.w,
                                query=args.query, text=args.text, layout_method=args.layout_method,
                                scan=args.scan, rows=args.rows, cols=args.cols, tile=args.tile, gap=args.gap,
                                colours=args.colours)
    except core.GridOptionError as e:
        parser.error(str(e))
    for note in result.notes:
        print(f"note: {note}")
    out.parent.mkdir(parents=True, exist_ok=True)
    result.image.save(out)
    print(f"{result.summary} -> {out} ({result.image.size[0]} x {result.image.size[1]} px, "
          f"{result.seconds:.1f} s)")
    if result.classes_line:
        print(result.classes_line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
