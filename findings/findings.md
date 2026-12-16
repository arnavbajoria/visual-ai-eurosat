Observations drafted by Claude, reviewed by Arnav (10-16 Dec 2026). Numbers use the corrected CLIP model (ViT-B-32-quickgelu, OpenAI weights).

### Features and similarity
- **CLIP neighbours agree with the label far more often than colour or texture** (a nearest-neighbour check, not a trained classifier). Same-class share of each tile's 10 nearest neighbours, all 27,000 tiles (chance about 10%): CLIP 86.4%, colour histogram 3×32 68.2%, LBP 67.8%, joint histogram 8×8×8 63.0%, average colour 51.7%, HOG 43.0%, Excess Green 31.9%.
- **Weakest classes for CLIP: Highway (70.0%) and River (73.2%)**, both classes where the labelled feature is a thin line. Their most common wrong neighbours are each other (River→Highway 9.7%, Highway→River 7.9%).
- **Histogram bin width matters more than joint vs separate channels.** At equal bins per channel the joint histogram wins (4/8/16 bins: 53.4 / 63.0 / 70.0%) over separate channels (8/16/32: 60.9 / 66.8 / 68.2%). 3×32 beats 8×8×8 only because its bins are narrower. Note the joint histogram is far larger (4,096 vs 48 numbers at 16 bins), finer joint bins were not tested beyond 16, and not every class benefits (Industrial falls from 79.5% to 76.4% (joint, 4 → 16 bins per channel)).

### Same-place effect (main finding; drafted by Claude, reviewed by Arnav)
Part of every feature's same-class score comes from neighbours that are close on the ground. Ruling out tiles within 100 km lowers the colour histogram from 68.2% to 53.5% and the 13-band statistics from 83.9% to 72.2%, but CLIP only from 86.4% to 82.7%. Colour similarity partly measures *where* a tile is, not only *what* it shows. Shared light and season, or similar local landscapes, could both explain this; we did not separate them.

Same-class share of the 10 nearest neighbours, all 27,000 tiles, with neighbours closer than each distance ruled out:

| Feature | Any neighbour | Beyond 25 km | Beyond 100 km | Beyond 250 km |
|---|---|---|---|---|
| CLIP | 86.4% | 84.1% | 82.7% | 81.3% |
| 13-band means and spreads | 83.9% | 76.7% | 72.2% | 69.3% |
| LBP | 67.8% | 65.2% | 63.9% | 62.7% |
| NDVI histogram | 65.4% | 62.2% | 60.4% | 58.9% |
| Colour histogram 3×32 | 68.2% | 57.5% | 53.5% | 50.9% |
| Joint histogram 8×8×8 | 63.0% | 55.6% | 52.1% | 49.4% |
| Average colour | 51.7% | 44.4% | 41.8% | 40.0% |
| HOG | 43.0% | 42.3% | 41.8% | 41.2% |
| Excess Green | 31.9% | 30.2% | 29.2% | 28.2% |

Table: `findings/same_place_effect.csv`.

### What the confusions look like (checked by eye)
- Highway tiles where the road is a thin line in a tile that is mostly fields (e.g. ES11057).
- Colour histograms match Highway to Residential by colour while ignoring layout (e.g. ES10486).
- Dark water and dark forest were hard for us to tell apart by eye: ES24712 and ES26896 are SeaLake tiles whose 10 CLIP neighbours are all Forest; ES05001 (Forest) is a dark blue-green tile we could not distinguish from water.
- In false colour (near-infrared shown as red) the difference is clear in our example tiles: the forest is red and the lake stays dark, while growing fields turn red and bare strips pale green (`findings/false_colour_examples.png`; Arnav's own observation, confirmed 16 Dec 2026).
- Brown, dry-looking PermanentCrop / HerbaceousVegetation tiles get confused (we tested whether this is a dry southern Europe effect: not supported, see "Region test" below).

### Maps (suggest structure; they do not prove it)
- t-SNE: Highway and River (also PermanentCrop and Pasture) form a core cluster plus a scattered tail.
- UMAP: SeaLake forms a long strand.

### Region test: tested with a rule fixed in advance (commit 0fbe040), not supported
**Hypothesis:** PermanentCrop and HerbaceousVegetation tiles are confused with each other because of dry southern Europe. **Rule, fixed before any result:** within each class, compare tiles south and north of 45°N; supported only if *both* classes are more confused in the south, with both 95% intervals above zero.

South minus north, in percentage points: the share of a tile's 10 colour-histogram neighbours that belong to the other class (95% interval from resampling 1°×1° map squares):

| Cutoff | HerbaceousVegetation → PermanentCrop | PermanentCrop → HerbaceousVegetation |
|---|---|---|
| **45°N (main)** | +6.6 (0.9 to 13.3) | -4.0 (-9.9 to 1.0) |
| 43°N | +5.9 (0.4 to 12.3) | +1.4 (-4.3 to 6.2) |
| 47°N | +6.6 (0.8 to 13.3) | -3.5 (-9.3 to 1.6) |
| 45°N, no neighbours within 100 km | +2.9 (-9.3 to 17.4) | -3.6 (-13.2 to 5.0) |

Only HerbaceousVegetation is more confused in the south, and that is no longer clear once nearby tiles are ruled out. The plot against latitude shows no steady trend (`findings/region_test.png`).

Limitations:
- Latitude is only a stand-in for dryness.
- The northern comparison group for PermanentCrop is thin: 683 of 2,500 tiles, 68% of them in just 5 map squares, and only 30 tiles north of 50°N.
- The intervals are wide, so this does not prove that there is no effect.

**Untested lead:** in an exploratory check of all 10 classes, Highway, Residential and River tiles had more neighbours from other classes in the south. This was not the question we fixed in advance and would need its own test. All numbers: `findings/region_test.csv`.

### Zero-shot labelling: CLIP sees the classes but our sentences miss them (drafted by Claude, reviewed by Arnav)
We gave each tile the class whose sentence was closest in CLIP. The class words and prompts were fixed before the first run (commit 59e3989), and every variant is reported.

| Variant | Accuracy |
|---|---|
| "a satellite photo of …" (main) | 43.2% |
| "an aerial photo of …" | 44.8% |
| "a photo of …" | 43.1% |
| Average of the three | 46.9% |
| OpenAI's published prompts | 46.2% |
| Always guessing the largest class | 11.1% |

- With the main wording, zero-shot almost never answers HerbaceousVegetation (0.1% of all guesses) and rarely River (0.9%) or PermanentCrop (1.2%). "Farm fields with annual crops" and "industrial buildings" act as attractor sentences: together they take 53% of all guesses.
- CLIP's image neighbours separate the same classes well: 70% (Highway) to 98% (Forest) of neighbours share the tile's class (`findings/zero_shot_vs_neighbours.png`). Our reading: CLIP's image space knows these landscapes, but the sentences we tried are poor descriptions of them from above. Wording matters: OpenAI's "brushland or shrubland" finds 25% of HerbaceousVegetation, ours 0.5%.
- Checked by eye (Arnav, 12 tiles, `findings/zero_shot_disagreements.png`): six River tiles called AnnualCrop or Industrial look like rivers, so the label is right and zero-shot is wrong. The Pasture tiles look like ordinary green fields, with near-tied scores, and the PermanentCrop tiles like brown field patchworks.
- Zero-shot compares tiles with sentences, never with other tiles, so the same-place effect cannot inflate it.

**Check against the CLIP paper: failed our pre-set margin, then traced to probable image-preparation differences.** The paper reports 49.4% for ViT-B/32 (Radford et al. 2021, arXiv 2103.00020, Table 11; 5,000 test tiles). We got 46.2% with OpenAI's prompts; our margin was 3 points. Our code does reproduce open_clip's published 50.44%: it scores 50.43% on their copies of 5,400 test tiles, but 45.7% on our JPGs of the same tiles (matched by their pixels, so a few may be wrong). We could not test the paper's own 5,000 tiles.

All numbers: `findings/zero_shot_accuracy.csv` and `findings/zero_shot_confusion.csv`.

### CLIP is sensitive to small image changes (drafted by Claude, reviewed by Arnav)
Saving tiles again as quality-75 JPEG changes pixels by under 3 brightness levels out of 255 on average, yet zero-shot with OpenAI's prompts falls from 45.7% to 30.7% on those 5,400 test tiles. On 5,400 random tiles (`fragility.py`), neighbour scores changed like this:

| Same-class neighbours | Original | JPEG 95 | JPEG 75 |
|---|---|---|---|
| CLIP, all tiles re-saved | 81.6% | 77.7% | 73.3% |
| CLIP, only the query re-saved | 86.2% | 79.9% | 64.6% |
| Colour histogram, all tiles re-saved | 58.2% | 58.7% | 59.2% |
| Colour histogram, only the query re-saved | 68.3% | 67.2% | 65.4% |

CLIP has the better neighbours on clean tiles, but the colour histogram is more robust. Our main results are unaffected, because all 27,000 tiles come from the same files and were processed in the same way.

What it looks like (Arnav's own observation, `findings/fragility_examples.png`): no visible difference at JPEG 95; slight blur and blockiness at JPEG 75, clearest in the Residential tile.

Limitations: we tested JPEG only here, and the "all re-saved" rows search 5,400 tiles instead of 27,000, so compare across a row, not between rows. All features: `findings/fragility.csv`.

### Grids
- The spiral moves cell by cell; the clipped Hilbert curve jumps on a 6×9 grid (bottom row).
- A CLIP walk keeps scene types together; a colour walk keeps colour bands but mixes content. Both get messy at the end (the last tiles are whatever is left).
- The text query "a river" also pulls in roads and highways, matching the River↔Highway confusion.
- The UMAP layout groups water/forest, fields, built-up areas and linear features.

### Hybrid weight w (greedy walks; drafted by Claude, reviewed by Arnav)
Hybrid similarity = w × colour histogram + (1 − w) × CLIP. Greedy walks over 400 tiles: 3 random subsets × 10 start tiles (one per class) = 30 walks per w. Mean ± standard deviation:

| w | Same-class steps | CLIP similarity per step | Colour similarity per step |
|---|---|---|---|
| 0 (CLIP only) | 68.9% ± 2.1 | 0.940 | 0.595 |
| 0.25 | 68.6% ± 1.9 | 0.935 | 0.783 |
| 0.5 | 66.3% ± 1.8 | 0.927 | 0.838 |
| 0.75 | 61.1% ± 1.7 | 0.913 | 0.869 |
| 1 (colour only) | 47.9% ± 1.8 | 0.881 | 0.883 |
| random order | 9.8% | 0.812-0.820 | 0.350-0.385 |

- w = 0.25 keeps almost all of CLIP's same-class steps (68.6% vs 68.9%) while colour similarity per step jumps from 0.595 to 0.783.
- Past w = 0.5, same-class steps fall quickly.
- Every w is far above random order on all three measures.
- For w below 1, the seed-0 subset scores about 3 points lower than the other two. On average the subset matters more than the start tile (start tiles within a subset vary by about 1 point, standard deviation), but only 3 subsets were tested.

### Individual tiles
- ES11865 (Industrial): storage tanks, but its CLIP neighbours are fields (AnnualCrop 6, PermanentCrop 4).
- ES11830 (Industrial): a harbour; all 10 CLIP neighbours are River.
- ES08885 (HerbaceousVegetation): three offset blue, green and red dots, very likely a moving aircraft. Sentinel-2 records its colour bands at slightly different times, so a moving object appears as colour-separated copies (Heiselberg 2019, *Sensors* 19(13):2873). The closest tile CLIP finds for this aircraft tile is another aircraft tile, ES01412 (AnnualCrop), with the same streak over a field. The match is weak and one-way (similarity 0.874, low for CLIP; ES01412's own nearest neighbours are ordinary fields at about 0.92).
- ES05501 (Forest): looks like striped rows (a possibly questionable label); its neighbours are AnnualCrop, PermanentCrop and Pasture.

### Outlier groups: hypothesis and count
**Hypothesis** (by eye, from 20 random outliers): tiles whose CLIP neighbours disagree with their label fall into three groups: mixed scenes (about half), look-alike classes (about a quarter) and dark uniform tiles (about a quarter).

**Count** of 100 random outliers (tiles with at most 4 of 10 CLIP neighbours in their own class; 95% intervals in brackets): mixed scene 49 (39-59%), look-alike class 31 (23-41%), dark uniform 12 (7-20%), unclear 7, looks mislabelled 1 (ES23260, a River tile that looks like a road junction). Mixed scenes and look-alike classes match the hypothesis; dark uniform tiles are fewer than a quarter.

The groups follow the classes:
- Mixed scenes: 22 of the 25 River outliers and 23 of the 24 Highway outliers (45 of the 49 mixed scenes). The labelled feature is typically a thin line through other land.
- Look-alike classes: 14 of the 17 PermanentCrop outliers and 7 of the 10 Pasture outliers (21 of the 31).
- Dark uniform: 7 of the 9 HerbaceousVegetation outliers, plus 3 Pasture and 2 SeaLake. All 12 have Forest as their most common neighbour class, and all are low-contrast (contrast 3.1-10.6, vs a median of 17.7 for the other 88).

**Method:** verdicts by Claude (claude.ai) from the sorting sheets; Arnav spot-checked 10 (#2, #9, #10, #17, #18, #50, #51, #59, #64, #93) and agreed with all 10. Because the verdicts are AI-made and the hypothesis was also drafted by Claude, the count is not an independent human test. Table: `findings/outlier_sorting_100.csv`.

**Blind check (seed 3):** Arnav and Claude (claude.ai) separately judged 15 fresh random outliers. 14 of 15 verdicts agree (93%, 95% interval 70% to 99%; Cohen's kappa 0.86). The one difference is ES16102 (PermanentCrop): mixed scene (Arnav), look-alike class (Claude). A first attempt (seed 2) was spoiled, because Arnav saw Claude's verdicts before judging, and was discarded. In the second, Claude's verdicts were sealed with a SHA-256 hash before the reveal (the hash was posted in the claude.ai chat before Claude's list was revealed); Arnav's were written before the reveal but reported after it. Only mixed scene and look-alike class occurred, so the check says nothing about "dark uniform" or "looks mislabelled".

### A correction along the way
The first CLIP features were built with the wrong activation function (GELU instead of the QuickGELU the OpenAI weights were trained with). After the fix, "a forest" finds 71 Forest tiles in the top 100 instead of 23, and CLIP's same-class score rose from 83.9% to 86.4%. Verified against OpenAI's original clip package: identical embeddings (cosine 1.00000 on 50 tiles).

*Similarity scores are relative (useful for ranking), not probabilities.*
