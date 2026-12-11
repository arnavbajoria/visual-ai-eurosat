Observations drafted by Claude, reviewed by Arnav (10-11 Dec 2026). Numbers use the corrected CLIP model (ViT-B-32-quickgelu, OpenAI weights).

### Features and similarity
- **CLIP neighbours agree with the label far more often than colour or texture** (a nearest-neighbour check, not a trained classifier). Same-class share of each tile's 10 nearest neighbours, all 27,000 tiles (chance about 10%): CLIP 86.4%, colour histogram 3×32 68.2%, LBP 67.8%, joint histogram 8×8×8 63.0%, average colour 51.7%, HOG 43.0%, Excess Green 31.9%.
- **Weakest classes for CLIP: Highway (70.0%) and River (73.2%)**, both classes where the labelled feature is a thin line. Their most common wrong neighbours are each other (River→Highway 9.7%, Highway→River 7.9%).
- **Histogram bin width matters more than joint vs separate channels.** At equal bins per channel the joint histogram wins (4/8/16 bins: 53.4 / 63.0 / 70.0%) over separate channels (8/16/32: 60.9 / 66.8 / 68.2%). 3×32 beats 8×8×8 only because its bins are narrower. Note the joint histogram is far larger (4,096 vs 48 numbers at 16 bins), finer joint bins were not tested beyond 16, and not every class benefits (Industrial falls from 79.5% to 76.4% (joint, 4 → 16 bins per channel)).

### What the confusions look like (checked by eye)
- Highway tiles where the road is a thin line in a tile that is mostly fields (e.g. ES11057).
- Colour histograms match Highway to Residential by colour while ignoring layout (e.g. ES10486).
- Dark water and dark forest were hard for us to tell apart by eye: ES24712 and ES26896 are SeaLake tiles whose 10 CLIP neighbours are all Forest; ES05001 (Forest) is a dark blue-green tile we could not distinguish from water.
- Brown, dry-looking PermanentCrop / HerbaceousVegetation tiles get confused (a possible region or climate effect, not tested).

### Maps (suggest structure; they do not prove it)
- t-SNE: Highway and River (also PermanentCrop and Pasture) form a core cluster plus a scattered tail.
- UMAP: SeaLake forms a long strand.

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

### A correction along the way
The first CLIP features were built with the wrong activation function (GELU instead of the QuickGELU the OpenAI weights were trained with). After the fix, "a forest" finds 71 Forest tiles in the top 100 instead of 23, and CLIP's same-class score rose from 83.9% to 86.4%. Verified against OpenAI's original clip package: identical embeddings (cosine 1.00000 on 50 tiles).

*Similarity scores are relative (useful for ranking), not probabilities.*
