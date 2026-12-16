"""
blind_check.py  -  do Arnav and Claude sort outliers into the same groups, judging separately?

The 100 outliers in findings/outlier_sorting_100.csv were sorted by Claude, so here 15 FRESH outliers
are judged twice: first by Arnav, then by Claude (claude.ai), each from the same sheet and without
seeing the other's answers.

Fresh = a CLIP outlier (at most 4 of 10 neighbours in its own class) that is not one of the 100, was
the main tile on an earlier review sheet, and is not named in our notes.
FIRST ATTEMPT (seed 2) SPOILED: Arnav saw Claude's verdicts before judging, so those 15 are left out too
and used for nothing. This is the second attempt, seed 3, fixed beforehand.

Run:  python blind_check.py             draws the sheets and an empty CSV (never overwrites the CSV)
      python blind_check.py --compare   once both CSVs are filled in
"""

import argparse
import re

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from config import CLASSES, PROJECT_DIR
from extract_features import load_metadata, load_rgb
from visual_analysis import (ANALYSIS_DIR, BLUE, FINDINGS_DIR, INK, K, ORANGE, SHORT, SORTING_CSV, VERDICTS,
                             get_neighbours, isolated_tiles, label_outliers)

N, SEED, PER_SHEET = 15, 3, 5
SHEET_DIR = PROJECT_DIR / "outputs" / "sorting"
SPOILED_CSV = FINDINGS_DIR / "blind_check_seed2_spoiled.csv"
ARNAV_CSV = FINDINGS_DIR / "blind_check_arnav.csv"
CLAUDE_CSV = FINDINGS_DIR / "blind_check_claude.csv"
OPTIONS = VERDICTS.split(" / ")


def already_seen(meta, labels, odd, idx, sim):
    """Ids of tiles that were sorted, were the main tile on a review sheet, or are named in our notes."""
    seen = set(pd.read_csv(SORTING_CSV)["id"]) | set(pd.read_csv(SPOILED_CSV)["id"])
    seen |= set(odd.groupby("class", sort=False).head(2)["id"])                # "most extreme" sheet
    seen |= set(odd.sample(n=20, random_state=0)["id"])                         # "typical cases" sheet
    seen |= set(isolated_tiles(meta, labels, idx, sim)["id"][:20])              # "most isolated" sheet
    for name, column in [("confused_pair_examples.csv", "query_id"), ("zero_shot_disagreements.csv", "id")]:
        seen |= set(pd.read_csv(ANALYSIS_DIR / name)[column])
    for name in ["findings/findings.md", "README.md", "CLAUDE.md"]:
        path = PROJECT_DIR / name
        seen |= set(re.findall(r"ES\d{5}", path.read_text())) if path.exists() else set()
    return seen


def draw_sheet(meta, labels, part, idx, sim, path, big=384, small=152):
    """One row per tile: the tile to judge, large, then its 8 nearest neighbours in two rows of four."""
    font, bold = ImageFont.load_default(size=14), ImageFont.load_default(size=18)
    margin, gap, title_h, label_h = 16, 10, 52, 36
    row_h = 2 * (small + label_h) + 34
    sheet = Image.new("RGB", (margin * 2 + big + 24 + 4 * (small + gap), title_h + len(part) * row_h), "white")
    d = ImageDraw.Draw(sheet)
    d.text((margin, 8), f"Blind check, tiles #{part['number'].min()}-#{part['number'].max()} (seed {SEED}). Left: the tile "
           "to judge. Right: its 8 nearest neighbours.\nBlue = same class as the tile, orange = different class. "
           "Numbers are relative similarities.", fill=INK, font=font)

    def put(t, x, y, size, colour):
        d.rectangle([x - 3, y - 3, x + size + 2, y + size + 2], outline=colour, width=3)
        sheet.paste(Image.fromarray(load_rgb(meta.loc[t, "path"])).resize((size, size), Image.NEAREST), (x, y))

    for r, (number, q) in enumerate(zip(part["number"], part["index"])):
        top = title_h + r * row_h
        put(q, margin, top, big, INK)
        same = (labels[idx[q]] == labels[q]).sum()
        d.text((margin, top + big + 6), f"#{number}  {meta.loc[q, 'id']}  {CLASSES[labels[q]]}  ({same}/{K} same)",
               fill=INK, font=bold)
        for j in range(8):
            t = idx[q, j]
            x = margin + big + 24 + (j % 4) * (small + gap)
            y = top + (j // 4) * (small + label_h)
            put(t, x, y, small, BLUE if labels[t] == labels[q] else ORANGE)
            name = CLASSES[labels[t]]
            d.text((x, y + small + 6), f"{SHORT.get(name, name)} {sim[q, j]:.2f}", fill=INK, font=font)
    sheet.save(path)


def draw():
    if ARNAV_CSV.exists():
        raise SystemExit(f"{ARNAV_CSV.name} already exists - not overwriting it (it may contain verdicts).")
    meta = load_metadata()
    labels = meta["class_idx"].to_numpy()
    idx, sim, _ = get_neighbours("clip")
    odd = label_outliers(meta, labels, idx, sim)
    fresh = odd[~odd["id"].isin(already_seen(meta, labels, odd, idx, sim))]
    sample = fresh.sample(n=N, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "number", np.arange(1, N + 1))
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    for page in range(0, N, PER_SHEET):
        draw_sheet(meta, labels, sample.iloc[page:page + PER_SHEET], idx, sim,
                   SHEET_DIR / f"blind_check_seed{SEED}_{page // PER_SHEET + 1}.png")
    sample[["number", "id", "class"]].assign(verdict="").to_csv(ARNAV_CSV, index=False)
    print(f"{len(odd):,} outliers, {len(fresh):,} fresh, {N} drawn.\nSheets: {SHEET_DIR}/blind_check_seed{SEED}_*.png"
          f"\nCSV to fill in: {ARNAV_CSV}")


def read_verdicts(path):
    table = pd.read_csv(path, keep_default_na=False)
    wrong = table[~table["verdict"].isin(OPTIONS)]
    if len(table) != N or len(wrong):
        raise SystemExit(f"{path.name}: needs {N} rows, each with one of: {VERDICTS}. "
                         f"Check row(s) {wrong['number'].tolist()}.")
    return table


def agreement(a, b):
    """Share of equal verdicts and its 95% Wilson interval (suits small samples)."""
    n, p, z = len(a), float(np.mean(np.asarray(a) == np.asarray(b))), 1.96
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def cohen_kappa(a, b):
    """Agreement beyond luck: (observed - expected) / (1 - expected), where "expected" is how often two
    judges with these same category counts would agree by chance. 1 = perfect, 0 = no better than luck."""
    a, b = np.asarray(a), np.asarray(b)
    expected = sum((a == o).mean() * (b == o).mean() for o in OPTIONS)
    return ((a == b).mean() - expected) / (1 - expected)


def compare():
    a, b = read_verdicts(ARNAV_CSV), read_verdicts(CLAUDE_CSV)
    assert a["id"].equals(b["id"]), "the two CSVs list different tiles"
    share, low, high = agreement(a["verdict"], b["verdict"])
    print(f"Agreement: {round(share * N)} of {N} = {share:.0%} (95% interval {low:.0%} to {high:.0%}); "
          f"Cohen's kappa {cohen_kappa(a['verdict'], b['verdict']):.2f}")
    both = a[["number", "id", "class"]].assign(arnav=a["verdict"], claude=b["verdict"])
    print("\nDifferent verdicts:\n" + both[both["arnav"] != both["claude"]].to_string(index=False))
    print("\nCounts:\n" + pd.DataFrame({"arnav": both["arnav"].value_counts(), "claude": both["claude"]
                                        .value_counts()}).reindex(OPTIONS).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Blind check of 15 fresh outliers.")
    ap.add_argument("--compare", action="store_true")
    compare() if ap.parse_args().compare else draw()
