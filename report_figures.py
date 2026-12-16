"""
report_figures.py  -  draws the figures for the report, all in the same style and print size.

Every figure is 6.5 inches wide (the text width of an A4 or Letter page) at 300 dpi, with text of at
least 7 points. Insert them at 100% size and the text stays readable.
Nothing is computed differently here: the numbers come from the saved tables and cached neighbours.

Run:  python report_figures.py       (after every other script, including the 13-band ones)
Writes findings/report_figures/fig1_...png to fig9_...png and captions.md
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import geography as geo
import multispectral as ms
import visual_ai_core as core
from config import CLASSES
from visual_analysis import (ANALYSIS_DIR, BLUE_RAMP, FINDINGS_DIR, INK, get_neighbours, neighbour_class_matrix,
                             same_class_share)

OUT = FINDINGS_DIR / "report_figures"
WIDTH, DPI = 6.5, 300
BLUE, ORANGE, GREY, LINE = "#0072B2", "#D55E00", "#666666", "#e3e7e5"
NAMES = [core.SHORT_CLASS.get(c, c) for c in CLASSES]
STYLE = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
         "ytick.labelsize": 7.5, "legend.fontsize": 8, "text.color": INK, "axes.labelcolor": INK,
         "xtick.color": INK, "ytick.color": INK, "axes.titlelocation": "left"}


def new_figure(height, rows=1, cols=1, **options):
    return plt.subplots(rows, cols, figsize=(WIDTH, height), dpi=DPI, layout="constrained", **options)


def heatmap(ax, table, columns, rows=None, hide_below=0.0):
    """Percentages as blue cells with the number written in each cell."""
    pct = 100 * np.asarray(table)
    ax.imshow(pct, cmap=BLUE_RAMP, vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(pct):
        if v >= hide_below:
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 55 else INK)
    ax.set_xticks(range(len(columns)), columns, rotation=45, ha="right", rotation_mode="anchor")
    if rows is not None:
        ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def picture(ax, image, title="", below=""):
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="center", fontsize=7.5, pad=3)
    ax.set_xlabel(below, fontsize=7.5, labelpad=3)


def same_place():
    labels = core.gg._meta()["class_idx"].to_numpy()           # exact values; the CSV is rounded
    table = geo.same_place_table(labels).sort_values("beyond_100km").reset_index(drop=True)
    fig, ax = new_figure(3.1)
    for y, row in table.iterrows():
        near, far = 100 * row["any"], 100 * row["beyond_100km"]
        ax.plot([far, near], [y, y], color="#b9c4bf", linewidth=3, zorder=1)
        ax.annotate(f"−{near - far:.1f}", (near, y), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=7.5)
    ax.scatter(100 * table["any"], table.index, color=BLUE, s=34, zorder=2, label="any neighbour")
    ax.scatter(100 * table["beyond_100km"], table.index, color=ORANGE, s=34, zorder=2, marker="D",
               label="none within 100 km")
    ax.set_yticks(table.index, [core.FEATURE_LABELS[f] for f in table["feature"]])
    ax.set_xlim(0, 100)
    ax.set_xlabel("same-class share of the 10 nearest neighbours (%); number = drop in points")
    ax.grid(axis="x", color=LINE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    return fig


def per_class():
    labels = core.gg._meta()["class_idx"].to_numpy()           # exact again: rounding twice can be off by 1
    order = pd.read_csv(ANALYSIS_DIR / "per_class_same_class.csv", index_col=0).index
    rows = []
    for feature in order:
        nbrs = get_neighbours(feature)[0]
        rows.append([*np.diag(neighbour_class_matrix(labels, nbrs)), same_class_share(labels, nbrs)])
    table = pd.DataFrame(rows, index=order)
    fig, ax = new_figure(3.0)
    heatmap(ax, table, [*NAMES, "All tiles"], [core.FEATURE_LABELS[f] for f in table.index])
    ax.axvline(len(CLASSES) - 0.5, color="white", linewidth=3)
    return fig


def two_matrices(left, right, left_title, right_title):
    fig, axes = new_figure(3.5, cols=2, sharey=True)
    heatmap(axes[0], left, NAMES, NAMES, hide_below=1)
    heatmap(axes[1], right, NAMES, hide_below=1)
    axes[0].set_title(left_title)
    axes[1].set_title(right_title)
    axes[0].set_ylabel("true class of the tile")
    return fig


def neighbour_matrix(feature):
    return neighbour_class_matrix(core.gg._meta()["class_idx"].to_numpy(), get_neighbours(feature)[0])


def confusions():
    return two_matrices(neighbour_matrix("clip"), neighbour_matrix("hist_concat"),
                        "CLIP: class of the neighbours (%)", "Colour histogram: class of the neighbours (%)")


def zero_shot():
    saved = pd.read_csv(FINDINGS_DIR / "zero_shot_confusion.csv", index_col=0).to_numpy()
    return two_matrices(saved, neighbour_matrix("clip"),
                        "Closest of ten sentences (%)", "Class of the 10 nearest tiles (%)")


def hybrid():
    summary = pd.read_csv(ANALYSIS_DIR / "hybrid_sweep_summary.csv")
    baseline = pd.read_csv(ANALYSIS_DIR / "hybrid_sweep_baseline.csv")
    fig, axes = new_figure(2.3, cols=3)
    for ax, (key, title, scale, top) in zip(axes, [("same_class", "Same-class steps (%)", 100, 100),
                                                   ("clip_smooth", "CLIP similarity per step", 1, 1),
                                                   ("colour_smooth", "Colour similarity per step", 1, 1)]):
        ax.errorbar(summary["w"], scale * summary[f"{key}_mean"], yerr=scale * summary[f"{key}_std"],
                    color=BLUE, marker="o", markersize=4, linewidth=1.5, capsize=3)
        base = scale * baseline[key].mean()
        ax.axhline(base, color=GREY, linestyle="--", linewidth=1)
        ax.annotate("random order", (0.5, base), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=7.5, color=GREY)
        ax.set_title(title)
        ax.set_ylim(0, top)
        ax.set_xticks(summary["w"], [f"{w:g}" for w in summary["w"]])
        ax.set_xlabel("w")
        ax.grid(axis="y", color=LINE, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def false_colour():
    meta = core.gg._meta()
    fig, axes = new_figure(4.6, rows=2, cols=3)
    for col, tile in enumerate(["ES03312", "ES24312", "ES00312"]):
        i = core.resolve_tile(tile)
        ndvi = np.nanmean(ms.ndvi(ms.read_tile(ms.ms_path(meta.loc[i]))[0]))
        picture(axes[0, col], core.tile_picture(i, 512), f"{tile} ({NAMES[meta.loc[i, 'class_idx']]})")
        picture(axes[1, col], core.tile_picture(i, 512, "false"), below=f"mean NDVI {ndvi:.2f}")
    axes[0, 0].set_ylabel("true colour", fontsize=8)
    axes[1, 0].set_ylabel("false colour", fontsize=8)
    return fig


def aircraft():
    i = core.resolve_tile("ES08885")
    fig = plt.figure(figsize=(WIDTH, 2.6), dpi=DPI, layout="constrained")
    grid = fig.add_gridspec(2, 7)
    picture(fig.add_subplot(grid[:, :2]), core.tile_picture(i, 512), "ES08885 (Herb. veg.)")
    for nb in core.neighbours(i, "clip"):
        k = nb["rank"] - 1
        name = core.SHORT_CLASS.get(nb["class"], nb["class"])
        picture(fig.add_subplot(grid[k // 5, 2 + k % 5]), core.tile_picture(nb["index"], 256),
                f"{nb['rank']}. {name}", f"{nb['similarity']:.3f}")
    return fig


def two_grids(left, right, left_title, right_title):
    fig, axes = new_figure(3.45, cols=2)
    for ax, options, title in [(axes[0], left, left_title), (axes[1], right, right_title)]:
        picture(ax, core.make_grid(tile=64, **options).image, title)
    return fig


def walks():
    walk = {"ordering": "walk", "scan": "zigzag", "query": "ES21560"}
    return two_grids({**walk, "feature": "clip"}, {**walk, "feature": "hist_concat"},
                     "CLIP walk", "Colour-histogram walk")


def layouts():
    return two_grids({"ordering": "random"}, {"ordering": "layout", "layout_method": "umap"},
                     "Random order", "CLIP map (UMAP) snapped to the grid")


FIGURES = [
    ("fig1_same_place", same_place,
     "Same-class share of each tile's 10 nearest neighbours, with any neighbour allowed and with neighbours within "
     "100 km ruled out (all 27,000 tiles): the colour histogram loses 14.7 points, CLIP 3.7."),
    ("fig2_per_class_heatmap", per_class,
     "Same-class share of the 10 nearest neighbours (%) for the seven RGB features, by class of the tile; Highway "
     "and River are CLIP's weakest classes."),
    ("fig3_confusion_clip_vs_colour", confusions,
     "Classes of the 10 nearest neighbours for CLIP (left) and the 3×32 colour histogram (right), as % of each row; "
     "cells below 1% are left blank."),
    ("fig4_hybrid_sweep", hybrid,
     "Greedy walks as the hybrid weight moves from CLIP only (w = 0) to colour only (w = 1): mean and standard "
     "deviation over 30 walks of 400 tiles; dashed line = random order."),
    ("fig5_false_colour", false_colour,
     "Three tiles in true colour (top) and false colour with near-infrared shown as red (bottom): the forest turns "
     "red, the water stays dark, growing fields turn red and bare strips pale green."),
    ("fig6_zero_shot_vs_neighbours", zero_shot,
     "Zero-shot labels from the main wording, \"a satellite photo of ...\" (left), against the classes of CLIP's 10 "
     "nearest tiles (right), as % of each row; cells below 1% are left blank. The two are different measurements."),
    ("fig7_aircraft_neighbours", aircraft,
     "ES08885, very likely a moving aircraft seen as offset blue, green and red dots, and its 10 nearest CLIP "
     "neighbours with their cosine similarity; the first, ES01412, shows the same streak over a field."),
    ("fig8_walks_clip_vs_colour", walks,
     "The same 400 tiles in a greedy walk from ES21560, laid out in a zigzag: CLIP keeps scene types together, the "
     "colour histogram keeps colour bands but mixes content."),
    ("fig9_random_vs_umap_layout", layouts,
     "The same 400 tiles in random order and placed by their CLIP map (UMAP), which groups water and forest, fields, "
     "built-up areas and linear features."),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Report figures", "", "Drawn by `report_figures.py`. Each is 6.5 inches wide at 300 dpi: insert at 100% size.",
             ""]
    with plt.rc_context(STYLE):
        for number, (name, draw, caption) in enumerate(FIGURES, 1):
            fig = draw()
            fig.savefig(OUT / f"{name}.png", dpi=DPI)
            plt.close(fig)
            lines.append(f"- **Figure {number}** (`{name}.png`): {caption}")
            print(f"findings/report_figures/{name}.png")
    (OUT / "captions.md").write_text("\n".join(lines) + "\n")
    print("findings/report_figures/captions.md")


if __name__ == "__main__":
    main()
