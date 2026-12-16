"""
zero_shot.py  -  label every tile with CLIP and ten sentences, using no labelled examples.

CLIP puts pictures and sentences in the same space. We write one sentence per class, and a tile gets
the class whose sentence is closest (highest cosine) to its picture. The EuroSAT labels are only used
afterwards, to mark the answers. No tile is compared with another tile, so the same-place effect
(see geography.py) cannot raise these scores.

RULES FIXED ON 16 DEC 2026, BEFORE ANY ZERO-SHOT ACCURACY WAS COMPUTED. Do not tune them.
  - the class words (NAMES) and the three templates (TEMPLATES) below
  - "satellite" is the main variant, because the project's text search already used that wording
  - "ensemble" = the average of the three sentence vectors, rescaled to length 1
  - "openai" = the class names and prompts OpenAI published for EuroSAT, averaged in the same way
  - every variant is reported; no class weights, no threshold
  - pipeline check: the CLIP paper reports 49.4% for ViT-B/32 on EuroSAT (Radford et al. 2021, arXiv
    2103.00020, Table 11; 5,000 test tiles, Table 9). "openai" within 3 points = the pipeline agrees
  - tiles to look at: the 4 largest confusions of the main variant (one direction per class pair,
    as in visual_analysis.py), 3 random tiles each (seed 0), leaving out the 100 sorted outliers
Not fully blind: earlier text searches had already shown how some similar phrases rank tiles.

Run:  python zero_shot.py            (after extract_features.py)
Writes outputs/analysis/zero_shot_accuracy.csv, zero_shot_confusion.csv, zero_shot_vs_neighbours.png,
       zero_shot_disagreements.png and .csv
"""

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import grid_generator as gg
from config import CACHE_DIR, CLASSES, CLIP_MODEL, CLIP_PRETRAINED, PROJECT_DIR
from extract_features import load_feature, load_metadata
from visual_analysis import (ANALYSIS_DIR, BLUE_RAMP, INK, SORTING_CSV, cached_or_compute,
                             get_neighbours, most_confused_pairs, neighbour_class_matrix)

NAMES = {
    "AnnualCrop": "farm fields with annual crops",
    "Forest": "a forest",
    "HerbaceousVegetation": "herbaceous vegetation",
    "Highway": "a highway",
    "Industrial": "industrial buildings",
    "Pasture": "pasture land",
    "PermanentCrop": "an orchard or a vineyard",
    "Residential": "a residential area",
    "River": "a river",
    "SeaLake": "a sea or a lake",
}
TEMPLATES = {
    "satellite": "a satellite photo of {}",
    "aerial": "an aerial photo of {}",
    "photo": "a photo of {}",
}
# From https://github.com/openai/CLIP/blob/main/data/prompts.md (section EuroSAT), word for word
OPENAI_NAMES = {
    "AnnualCrop": "annual crop land",
    "Forest": "forest",
    "HerbaceousVegetation": "brushland or shrubland",
    "Highway": "highway or road",
    "Industrial": "industrial buildings or commercial buildings",
    "Pasture": "pasture land",
    "PermanentCrop": "permanent crop land",
    "Residential": "residential buildings or homes or apartments",
    "River": "river",
    "SeaLake": "lake or sea",
}
OPENAI_TEMPLATES = ["a centered satellite photo of {}.", "a centered satellite photo of a {}.",
                    "a centered satellite photo of the {}."]
MAIN = "satellite"
PAPER_ACCURACY, PAPER_MARGIN = 0.494, 0.03
VARIANTS = {                                                # variant -> (names, templates to average)
    **{key: (NAMES, [template]) for key, template in TEMPLATES.items()},
    "ensemble": (NAMES, list(TEMPLATES.values())),
    "openai": (OPENAI_NAMES, OPENAI_TEMPLATES),
}


# ---------------------------------------------------------------- the method

def average_vectors(vectors):
    """Mean of several sets of unit-length vectors, rescaled to length 1. Shape (sets, classes, d)."""
    mean = np.mean(vectors, axis=0)
    return mean / np.linalg.norm(mean, axis=1, keepdims=True)


def class_vectors(variant, embed=gg.text_embedding):
    """One unit-length sentence vector per class, in the order of CLASSES."""
    names, templates = VARIANTS[variant]
    return average_vectors([[embed(t.format(names[c])) for c in CLASSES] for t in templates])


def get_class_vectors(variant):
    """class_vectors, cached; the cache is dropped if a sentence or the CLIP model changes."""
    names, templates = VARIANTS[variant]
    settings = {"rows": len(CLASSES), "model": CLIP_MODEL, "weights": CLIP_PRETRAINED,
                "sentences": [t.format(names[c]) for t in templates for c in CLASSES]}
    arrays, _ = cached_or_compute(CACHE_DIR / "text", f"zero_shot_{variant}", settings,
                                  lambda: {"vectors": class_vectors(variant)})
    return arrays["vectors"]


def predict(tiles, texts):
    """Cosine of every tile with every class sentence, and the class with the highest one."""
    scores = np.asarray(tiles, dtype=np.float64) @ texts.T
    return scores.argmax(axis=1), scores


def confusion_matrix(labels, guess):
    """M[a, b] = share of class-a tiles that were labelled b (rows sum to 1)."""
    c = len(CLASSES)
    counts = np.bincount(labels * c + guess, minlength=c * c).reshape(c, c)
    return counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)


# ---------------------------------------------------------------- pictures

def plot_side_by_side(zero, neighbours, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), dpi=130, sharey=True)
    for ax, matrix, title, xlabel in [
            (axes[0], zero, f'Zero-shot: "{TEMPLATES[MAIN].format("...")}"', "class given by the closest sentence"),
            (axes[1], neighbours, "CLIP neighbours (any distance)", "class of the 10 nearest tiles")]:
        pct = 100 * matrix
        ax.imshow(pct, cmap=BLUE_RAMP, vmin=0, vmax=100, aspect="auto")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if pct[i, j] > 55 else INK)
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=40, ha="right", fontsize=9)
        ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=9)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel(xlabel)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("true class")
    fig.text(0.01, 0.012, "% of each row. Not the same measurement: left, one label per tile from ten sentences, no "
             "labelled tiles used; right, the classes of each tile's 10 nearest labelled tiles.", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def pick_disagreements(meta, labels, guess, pairs, skip_ids, n=3, seed=0):
    """n random tiles for each confusion (true class a, labelled b), never one listed in skip_ids."""
    rng = np.random.default_rng(seed)
    allowed = ~meta["id"].isin(skip_ids).to_numpy()
    return [(a, b, share, np.sort(rng.choice(np.flatnonzero((labels == a) & (guess == b) & allowed), n,
                                             replace=False)))
            for a, b, share in pairs]


def draw_disagreements(meta, scores, picks, path, size=256):
    font, bold = ImageFont.load_default(size=14), ImageFont.load_default(size=17)
    gap, head, foot = 16, 34, 46
    n = len(picks[0][3])
    sheet = Image.new("RGB", (gap + n * (size + gap), len(picks) * (head + size + foot)), "white")
    d = ImageDraw.Draw(sheet)
    records = []
    for r, (a, b, share, tiles) in enumerate(picks):
        top = r * (head + size + foot)
        d.text((gap, top + 10), f"label {CLASSES[a]}, zero-shot says {CLASSES[b]}  ({share:.0%} of {CLASSES[a]})",
               fill="black", font=bold)
        for c, i in enumerate(tiles):
            x = gap + c * (size + gap)
            row = meta.iloc[i]
            tile = Image.open(PROJECT_DIR / row["path"]).convert("RGB").resize((size, size), Image.NEAREST)
            sheet.paste(tile, (x, top + head))
            d.text((x, top + head + size + 4), f"{row['id']}   cosine: label {scores[i, a]:.3f}, "
                   f"guess {scores[i, b]:.3f}", fill="black", font=font)
            records.append({"id": row["id"], "label": CLASSES[a], "zero_shot": CLASSES[b],
                            "cosine_label": scores[i, a], "cosine_zero_shot": scores[i, b]})
    sheet.save(path)
    return pd.DataFrame(records)


def main():
    meta = load_metadata()
    labels, tiles = meta["class_idx"].to_numpy(), load_feature("clip")
    guess, scores, rows = {}, {}, []
    for variant in VARIANTS:
        guess[variant], scores[variant] = predict(tiles, get_class_vectors(variant))
        right = guess[variant] == labels
        per_class = {c: right[labels == i].mean() for i, c in enumerate(CLASSES)}
        rows.append({"variant": variant, "accuracy": right.mean(),
                     "mean_per_class": np.mean(list(per_class.values())), **per_class})
    table = pd.DataFrame(rows)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(ANALYSIS_DIR / "zero_shot_accuracy.csv", index=False, float_format="%.5f")

    baseline = np.bincount(labels).max() / len(labels)
    print(f"Zero-shot accuracy (%), all {len(meta):,} tiles; always guessing the largest class: {baseline:.1%}")
    print((table.set_index("variant") * 100).round(1).T.to_string())
    ours = table.set_index("variant").loc["openai", "accuracy"]
    verdict = "agrees" if abs(ours - PAPER_ACCURACY) <= PAPER_MARGIN else "DOES NOT AGREE: look for a cause"
    print(f"\nPipeline check: openai variant {ours:.1%}, CLIP paper {PAPER_ACCURACY:.1%} "
          f"(5,000 test tiles), margin {100 * PAPER_MARGIN:.0f} points -> {verdict}")

    zero = confusion_matrix(labels, guess[MAIN])
    pd.DataFrame(zero, CLASSES, CLASSES).to_csv(ANALYSIS_DIR / "zero_shot_confusion.csv", float_format="%.4f")
    plot_side_by_side(zero, neighbour_class_matrix(labels, get_neighbours("clip")[0]),
                      ANALYSIS_DIR / "zero_shot_vs_neighbours.png")
    print(f"\nHow often each class is given, {MAIN} (% of all tiles):",
          {c: round(100 * float((guess[MAIN] == i).mean()), 1) for i, c in enumerate(CLASSES)})

    pairs = most_confused_pairs(zero)
    picks = pick_disagreements(meta, labels, guess[MAIN], pairs, pd.read_csv(SORTING_CSV)["id"])
    records = draw_disagreements(meta, scores[MAIN], picks, ANALYSIS_DIR / "zero_shot_disagreements.png")
    records.to_csv(ANALYSIS_DIR / "zero_shot_disagreements.csv", index=False, float_format="%.4f")
    print("\nTiles to look at:")
    print(records.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
