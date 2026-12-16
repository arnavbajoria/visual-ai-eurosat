"""
findings_tour.py  -  the eight stops of the findings tour, shown first in both apps.

The words repeat findings that Arnav has approved in findings/findings.md; nothing new is claimed here.
Every stop has one finding, one picture and one thing to look for. Some stops also have a `preset`:
the controls that open a matching live grid (anything not named keeps its value in DEFAULTS).

Run:  python findings_tour.py       draws the pictures made for the tour (findings/tour_*.png); they are
                                    in Git, so the apps do not need this step
"""

from pathlib import Path

import numpy as np

FINDINGS = Path(__file__).resolve().parent / "findings"

# The apps' controls and their starting values (one list, so both apps start the same way)
DEFAULTS = {"ordering": "query", "scan": "spiral", "feature": "clip", "w": 0.5, "query": "ES21560", "text": "",
            "subset": "stratified", "n": 400, "classes": [], "seed": 0, "rows": 0, "cols": 0, "tile": 32,
            "layout_method": "umap", "colours": "rgb", "nb_feature": "clip", "far": False, "chosen": ""}

STOPS = [
    {"title": "CLIP groups by content, colour by colour",
     "finding": "A walk that always steps to the most similar unused tile stays in the same class for **68.9%** of its "
                "steps with CLIP, but only **47.9%** with the colour histogram. Random order gives 9.8%.",
     "look": "On the left, towns, fields and water form stretches. On the right the colours flow smoothly, but the "
             "contents are mixed.",
     "picture": "tour_walks.png",
     "button": "Open the CLIP walk", "preset": {"ordering": "walk", "scan": "zigzag"}},
    {"title": "Similar tiles are often simply nearby",
     "finding": "Our main finding. Ruling out neighbours within 100 km lowers the colour histogram from **68.2% to "
                "53.5%** and the 13-band statistics from **83.9% to 72.2%**, but CLIP only from **86.4% to 82.7%**. "
                "Colour similarity partly measures where a tile is, not only what it shows.",
     "look": "The longer the line, the more that feature depends on nearby tiles. Shared light and season, or "
             "similar local landscapes, could both explain it; we did not separate them.",
     "picture": "tour_same_place.png",
     "button": "Open a clear example (100 km switch)",
     "preset": {"query": "ES20432", "chosen": "ES20432", "nb_feature": "hist_concat"}},   # 10 of 10 -> 5 of 10
    {"title": "Dark lake or dark forest? Near-infrared can tell",
     "finding": "Some dark water and dark forest tiles look alike in true colour. In false colour, which shows "
                "near-infrared as red, the difference is clear in our example tiles.",
     "look": "The forest turns red and the lake stays dark. Growing fields turn red too, and bare strips turn pale "
             "green.",
     "picture": "false_colour_examples.png",
     "button": "Open forest and lake tiles in false colour",
     "preset": {"classes": ["Forest", "SeaLake"], "query": "ES24712", "chosen": "ES24712", "n": 196,
                "colours": "false"}},
    {"title": "Why some tiles don't match their neighbours",
     "finding": "We sorted 100 random tiles whose CLIP neighbours mostly belong to another class: **49 mixed scenes**, "
                "**31 look-alike classes**, **12 dark uniform tiles**, 7 unclear and 1 that looks mislabelled.",
     "look": "In mixed scenes the labelled road or river is typically a thin line through other land. Claude gave "
             "the verdicts; Arnav spot-checked 10 and agreed with all 10.",
     "picture": "tour_outliers.png",
     "button": None, "preset": None},
    {"title": "The aircraft streak",
     "finding": "ES08885 shows three offset blue, green and red dots, very likely a moving aircraft: Sentinel-2 records "
                "its colour bands at slightly different times. The closest tile CLIP finds is another aircraft tile, "
                "ES01412, over different land.",
     "look": "The same streak in both tiles. The match is weak (0.874, low for CLIP) and one-way: ES01412's own "
             "nearest neighbours are ordinary fields.",
     "picture": "tour_aircraft.png",
     "button": "Open ES08885 and the 100 tiles most like it",
     "preset": {"subset": "top", "n": 100, "query": "ES08885", "chosen": "ES08885"}},
    {"title": "CLIP sees the classes, but our sentences miss them",
     "finding": "Labelling each tile with the closest of ten sentences is right for **43.2%** of tiles with our main "
                "wording (always guessing the largest class: 11.1%). CLIP's image neighbours separate the same "
                "classes far better.",
     "look": "On the left, two columns attract tiles from many classes: “farm fields with annual crops” and "
             "“industrial buildings”. On the right, most of the weight sits on the diagonal.",
     "picture": "tour_zero_shot.png",
     "button": "Open the 100 best tiles for “a river”",
     "preset": {"subset": "top", "n": 100, "ordering": "text", "text": "a river"}},
    {"title": "A small JPEG change, a big drop",
     "finding": "When only the query tile is saved again as a quality-75 JPEG, the share of CLIP neighbours in the same "
                "class falls from **86.2% to 64.6%**. The colour histogram barely moves: 68.3% to 65.4%.",
     "look": "No visible difference at JPEG 95; slight blur and blockiness at JPEG 75, clearest in the "
             "Residential tile.",
     "picture": "fragility_examples.png",
     "button": None, "preset": None},
    {"title": "The dry-south idea: tested, not supported",
     "finding": "We thought PermanentCrop and HerbaceousVegetation were confused because of dry southern Europe. With "
                "a rule fixed in advance, both classes had to be more confused south of 45°N. Only one was.",
     "look": "The lines jump up and down with no steady trend. Latitude is only a stand-in for dryness, and the "
             "wide intervals mean this does not prove there is no effect.",
     "picture": "region_test.png",
     "button": None, "preset": None},
]


def controls_for(stop):
    """Every control's value for a stop's preset."""
    return {**DEFAULTS, **stop["preset"]}


# ---------------------------------------------------------------- pictures made for the tour

def _text(d, xy, text, size=18):
    from PIL import ImageFont
    d.text(xy, text, fill="#1b2622", font=ImageFont.load_default(size=size))


def draw_walks(path):
    from PIL import Image, ImageDraw
    import visual_ai_core as core
    images = [core.make_grid(ordering="walk", scan="zigzag", query="ES21560", feature=f).image
              for f in ("clip", "hist_concat")]
    w, h = images[0].size
    sheet = Image.new("RGB", (2 * w + 40, h + 44), "white")
    d = ImageDraw.Draw(sheet)
    for x, image, title in zip((0, w + 40), images, ("CLIP walk", "Colour-histogram walk")):
        _text(d, (x, 4), title, 28)
        sheet.paste(image, (x, 44))
    sheet.save(path)


def draw_same_place(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import geography as geo
    import visual_ai_core as core
    labels = core.gg._meta()["class_idx"].to_numpy()          # exact values; the CSV is rounded
    table = geo.same_place_table(labels).sort_values("beyond_100km").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    for y, row in table.iterrows():
        any_, far = 100 * row["any"], 100 * row["beyond_100km"]
        ax.plot([far, any_], [y, y], color="#b9c4bf", linewidth=4, solid_capstyle="round", zorder=1)
        ax.annotate(f"−{any_ - far:.1f}", (any_, y), xytext=(9, 0), textcoords="offset points", va="center",
                    fontsize=9, color="#1b2622")
    ax.scatter(100 * table["any"], table.index, color="#0072B2", s=64, zorder=2, label="any neighbour")
    ax.scatter(100 * table["beyond_100km"], table.index, color="#D55E00", s=64, zorder=2, marker="D",
               label="none within 100 km")
    ax.set_yticks(table.index, [core.FEATURE_LABELS[f] for f in table["feature"]])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(table) - 0.4)
    ax.set_xlabel("% of the 10 nearest neighbours with the same class (number: the drop, in points)")
    ax.grid(axis="x", color="#e8ecea")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    fig.legend(loc="upper center", ncols=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)


def draw_outliers(path, each=5, size=176):
    """`each` random tiles (seed 0) from the three large groups of findings/outlier_sorting_100.csv."""
    from PIL import Image, ImageDraw
    import pandas as pd
    import visual_ai_core as core
    table = pd.read_csv(FINDINGS / "outlier_sorting_100.csv")
    left, gap, row_h = 190, 12, size + 52
    sheet = Image.new("RGB", (left + each * (size + gap), 3 * row_h), "white")
    d = ImageDraw.Draw(sheet)
    for r, group in enumerate(["mixed scene", "look-alike class", "dark uniform"]):
        members = table[table["verdict"] == group]
        _text(d, (0, r * row_h + size // 2 - 24), group, 21)
        _text(d, (0, r * row_h + size // 2), f"{len(members)} of 100", 19)
        shown = members.sample(each, random_state=0).sort_values("number")
        for c, (tile, name) in enumerate(zip(shown["id"], shown["class"])):
            x = left + c * (size + gap)
            sheet.paste(core.tile_picture(core.resolve_tile(tile), size), (x, r * row_h))
            _text(d, (x, r * row_h + size + 4), f"{tile}\n{core.SHORT_CLASS.get(name, name)}", 17)
    sheet.save(path)


def draw_zero_shot(path):
    """The same two tables as findings/zero_shot_vs_neighbours.png, with larger text for the tour."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import visual_ai_core as core
    from visual_analysis import BLUE_RAMP, INK, get_neighbours, neighbour_class_matrix
    labels = core.gg._meta()["class_idx"].to_numpy()
    zero = pd.read_csv(FINDINGS / "zero_shot_confusion.csv", index_col=0).to_numpy()
    tables = [("Closest sentence", zero),
              ("10 nearest tiles", neighbour_class_matrix(labels, get_neighbours("clip")[0]))]
    names = [core.SHORT_CLASS.get(c, c) for c in core.CLASSES]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), dpi=130, sharey=True)
    for ax, (title, table) in zip(axes, tables):
        ax.imshow(100 * table, cmap=BLUE_RAMP, vmin=0, vmax=100, aspect="auto")
        for (a, b), v in np.ndenumerate(100 * table):
            if v >= 1:                                          # leave the near-empty cells blank
                ax.text(b, a, f"{v:.0f}", ha="center", va="center", fontsize=11, color="white" if v > 55 else INK)
        ax.set_xticks(range(10), names, rotation=45, ha="right", fontsize=12)
        ax.set_yticks(range(10), names, fontsize=12)
        ax.set_title(f"{title} (% of each row)", fontsize=13, loc="left")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("true class", fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw_aircraft(path, size=384):
    from PIL import Image, ImageDraw
    import visual_ai_core as core
    sheet = Image.new("RGB", (2 * size + 24, size + 34), "white")
    d = ImageDraw.Draw(sheet)
    for x, tile in ((0, "ES08885"), (size + 24, "ES01412")):
        i = core.resolve_tile(tile)
        _text(d, (x, 4), f"{tile} ({core.tile_details(i)['class']})")
        sheet.paste(core.tile_picture(i, size), (x, 34))
    sheet.save(path)


if __name__ == "__main__":
    for draw, name in [(draw_walks, "tour_walks.png"), (draw_same_place, "tour_same_place.png"),
                       (draw_outliers, "tour_outliers.png"), (draw_aircraft, "tour_aircraft.png"), (draw_zero_shot, "tour_zero_shot.png")]:
        draw(FINDINGS / name)
        print("findings/" + name)
