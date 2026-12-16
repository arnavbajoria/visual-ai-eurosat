# Report figures

Drawn by `report_figures.py`. Each is 6.5 inches wide at 300 dpi: insert at 100% size.

- **Figure 1** (`fig1_same_place.png`): Same-class share of each tile's 10 nearest neighbours, with any neighbour allowed and with neighbours within 100 km ruled out (all 27,000 tiles): the colour histogram loses 14.7 points, CLIP 3.7.
- **Figure 2** (`fig2_per_class_heatmap.png`): Same-class share of the 10 nearest neighbours (%) for the seven RGB features, by class of the tile; Highway and River are CLIP's weakest classes.
- **Figure 3** (`fig3_confusion_clip_vs_colour.png`): Classes of the 10 nearest neighbours for CLIP (left) and the 3×32 colour histogram (right), as % of each row; cells below 1% are left blank.
- **Figure 4** (`fig4_hybrid_sweep.png`): Greedy walks as the hybrid weight moves from CLIP only (w = 0) to colour only (w = 1): mean and standard deviation over 30 walks of 400 tiles; dashed line = random order.
- **Figure 5** (`fig5_false_colour.png`): Three tiles in true colour (top) and false colour with near-infrared shown as red (bottom): the forest turns red, the water stays dark, growing fields turn red and bare strips pale green.
- **Figure 6** (`fig6_zero_shot_vs_neighbours.png`): Zero-shot labels from the main wording, "a satellite photo of ..." (left), against the classes of CLIP's 10 nearest tiles (right), as % of each row; cells below 1% are left blank. The two are different measurements.
- **Figure 7** (`fig7_aircraft_neighbours.png`): ES08885, very likely a moving aircraft seen as offset blue, green and red dots, and its 10 nearest CLIP neighbours with their cosine similarity; the first, ES01412, shows the same streak over a field.
- **Figure 8** (`fig8_walks_clip_vs_colour.png`): The same 400 tiles in a greedy walk from ES21560, laid out in a zigzag: CLIP keeps scene types together, the colour histogram keeps colour bands but mixes content.
- **Figure 9** (`fig9_random_vs_umap_layout.png`): The same 400 tiles in random order and placed by their CLIP map (UMAP), which groups water and forest, fields, built-up areas and linear features.
