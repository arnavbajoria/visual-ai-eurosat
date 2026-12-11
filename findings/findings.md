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

### Individual tiles
- ES11865 (Industrial): storage tanks, but its CLIP neighbours are fields (AnnualCrop 6, PermanentCrop 4).
- ES11830 (Industrial): a harbour; all 10 CLIP neighbours are River.
- ES08885 (HerbaceousVegetation): three offset blue, green and red dots, very likely a moving aircraft. Sentinel-2 records its colour bands at slightly different times, so a moving object appears as colour-separated copies (Heiselberg 2019, *Sensors* 19(13):2873). The closest tile CLIP finds for this aircraft tile is another aircraft tile, ES01412 (AnnualCrop), with the same streak over a field. The match is weak and one-way (similarity 0.874, low for CLIP; ES01412's own nearest neighbours are ordinary fields at about 0.92).
- ES05501 (Forest): looks like striped rows (a possibly questionable label); its neighbours are AnnualCrop, PermanentCrop and Pasture.

### Hypothesis (not yet a finding)
Tiles whose CLIP neighbours disagree with their label fall into three groups: mixed scenes (about half), look-alike classes (about a quarter) and dark uniform tiles (about a quarter). Estimated by eye from 20 random outliers; a count of 100 tiles is planned.

### A correction along the way
The first CLIP features were built with the wrong activation function (GELU instead of the QuickGELU the OpenAI weights were trained with). After the fix, "a forest" finds 71 Forest tiles in the top 100 instead of 23, and CLIP's same-class score rose from 83.9% to 86.4%. Verified against OpenAI's original clip package: identical embeddings (cosine 1.00000 on 50 tiles).

*Similarity scores are relative (useful for ranking), not probabilities.*
