# Visual Intelligence Studio: EuroSAT Visual Explorer

An interactive explorer for 27,000 Sentinel-2 satellite tiles: arrange them into grids by similarity, click a tile to see its nearest neighbours, search by text with CLIP, and look at where features agree and disagree with the land-use labels.

- **Student:** Arnav Bajoria, student ID SIASUG20230061
- **Course:** Visual AI (DATA434/CS434), Prof. Lakshmanan Nataraj, mini project "Visual Intelligence Studio"
- **Report:** [Visual_Intelligence_Studio_Report.pdf](report/Visual_Intelligence_Studio_Report.pdf)
- **Video (about 3 min):** https://youtu.be/N0L_1NHM0xc

![Gradio app: a tile and its 10 nearest neighbours](docs/screenshots/gradio_click_tile.png)

## What is in this repository

| File | What it does |
|---|---|
| `prepare_dataset.py` | Downloads EuroSAT, gives each tile a stable id (ES00001..ES27000), writes `metadata.csv` and 32×32 thumbnails |
| `config.py` | Paths, class names, the list of features |
| `extract_features.py` | Computes the 7 features once and caches them in `cache/features/` |
| `visual_analysis.py` | Nearest neighbours, per-class scores, confusion tables, PCA / t-SNE / UMAP maps, outliers (figures in `outputs/analysis/`) |
| `grid_generator.py` | Orderings × scan patterns → one Pillow image |
| `hybrid_sweep.py` | Experiment: how the hybrid weight w changes greedy walks (10 start tiles × 3 subsets) |
| `multispectral.py` | Optional, needs the 13-band download: tile locations, NDVI, 13-band statistics, false-colour thumbnails |
| `geography.py` | Same-place effect (neighbours within 25 / 100 / 250 km ruled out) and the north/south region test |
| `zero_shot.py` | Labels every tile with CLIP and ten sentences, and checks the result against the CLIP paper |
| `fragility.py` | Do the scores survive saving the tiles again as JPEG? |
| `blind_check.py` | Compares Arnav's and Claude's separate verdicts on 15 outlier tiles |
| `visual_ai_core.py` | Shared logic used by all three front ends |
| `native_python.py` | Command-line front end |
| `app_gradio.py`, `app_streamlit.py` | The two web apps (local only) |
| `findings_tour.py` | The eight stops of the findings tour shown in both apps |
| `report_figures.py` | Draws the report's figures into `findings/report_figures/` |
| `findings/` | Findings text, published result tables, pictures, the outlier-sorting tables |
| `tests/` | Automated tests |

The apps and the CLI only **load** cached features; nothing is re-extracted when they start.

## Dataset

- **EuroSAT (RGB version)**, Helber et al. 27,000 Sentinel-2 tiles, 64×64 px, 10 land-use classes:
  AnnualCrop 3000, Forest 3000, HerbaceousVegetation 3000, Highway 2500, Industrial 2500, Pasture 2000, PermanentCrop 2500, Residential 3000, River 2500, SeaLake 3000.
- **Source:** https://zenodo.org/records/7711810 (`EuroSAT_RGB.zip`, 94.7 MB, MD5 `f46e308c4d50d4bf32fedad2d3d62f3b`). Project page: https://github.com/phelber/EuroSAT
- **Licence:** MIT (EuroSAT, Helber et al.). The images are Copernicus Sentinel-2 data; see Credits.
- **Download:** automatic. `prepare_dataset.py` downloads the zip into `data/` and checks its MD5. If the download fails, download the zip by hand from the Zenodo link and put it at `data/EuroSAT_RGB.zip`, then rerun.
- **Optional 13-band version:** `EuroSAT_MS.zip` from the same Zenodo page (2.07 GB, MD5 `091174add3c8e680a49244acf185b9f0`), the same 27,000 tiles with all 13 Sentinel-2 bands and their map position. See [Optional: the 13-band data](#optional-the-13-band-data).
- The dataset itself is **not** in this repository.

## Setup from a fresh clone

Tested on macOS (Apple silicon) with **Python 3.14.6**. Every package has wheels for this setup.

```bash
git clone https://github.com/arnavbajoria/visual-ai-eurosat.git
cd visual-ai-eurosat
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then build the data and caches, in this order (each step skips work that is already cached):

```bash
python prepare_dataset.py      # download + ids + metadata.csv + thumbnails
python extract_features.py     # 7 features -> cache/features/ (CLIP: ~600 MB weights on first run, ~3 min on Apple GPU)
python visual_analysis.py      # neighbours, maps, outliers, figures (~3 min first time, ~45 s afterwards)
```

`extract_features.py --device cpu` runs CLIP without the Apple GPU.

### Optional: the 13-band data

Everything above works without this step. It adds near-infrared: the NDVI and 13-band features and the false-colour view. It needs a 2.07 GB download and about 5 GB of free disk space.

```bash
curl -L -o data/EuroSAT_MS.zip "https://zenodo.org/records/7711810/files/EuroSAT_MS.zip?download=1"
md5 data/EuroSAT_MS.zip        # Linux: md5sum. Must be 091174add3c8e680a49244acf185b9f0
mkdir -p data/raw_ms
unzip -q data/EuroSAT_MS.zip -d data/raw_ms
python multispectral.py
```

If `curl` fails, download `EuroSAT_MS.zip` by hand from https://zenodo.org/records/7711810, put it at `data/EuroSAT_MS.zip` and continue from the `md5` line. The tiles must end up in `data/raw_ms/EuroSAT_MS/<Class>/`. Unzipping took 21 s and `multispectral.py` about 1 min on our Mac.

| | RGB data only | With the 13-band data |
|---|---|---|
| Both apps, the command line | yes | yes |
| Findings tour | yes, but the false-colour stop opens its live grid in true colour | yes |
| The 7 RGB features, CLIP text search, maps, hybrid sweep | yes | yes |
| `zero_shot.py`, `fragility.py` | yes | yes |
| Tile locations and the "Ignore tiles within 100 km" switch | yes (`locations.csv` is in this repository) | yes |
| `ndvi_hist` and `ms_stats` features, false colour | no (the apps hide them and say why) | yes |
| `geography.py`, `report_figures.py` | no (they need all nine features; they stop with "'ndvi_hist' is not in the feature cache. Run:  python multispectral.py") | yes |

## Running it

**Command line** (writes one image to `outputs/grids/`):

```bash
python native_python.py --ordering query --query ES21560 --scan spiral
python native_python.py --ordering text --text "a forest" --subset top --rows 10 --cols 10 --scan spiral
python native_python.py --ordering walk --query ES21560 --feature hybrid --w 0.5 --scan zigzag
python native_python.py --ordering layout --layout-method umap
python native_python.py --help    # all options
```

**Gradio app:** `python app_gradio.py`, then open http://127.0.0.1:7860

**Streamlit app:** `streamlit run app_streamlit.py`, then open http://localhost:8501

**Findings tour:** both apps open on the **Findings tour** tab, eight stops with one finding and one picture each. Use **Next** and **Back**; on some stops another button opens a matching live grid in the **Grid** tab. The full text, with methods and limitations, is under "All findings, with methods and limitations" below the tour. The **Maps** tab shows the PCA, t-SNE and UMAP maps.

![The findings tour](docs/screenshots/gradio_tour.png)

Both apps run only on your own computer (no public share link). In the **Grid** tab, build a grid and click any tile (or type an id such as ES08885) to see its details and its 10 nearest neighbours. The chosen tile is outlined in orange and its neighbours in blue.

| Gradio | Streamlit |
|---|---|
| ![Gradio: ES08885](docs/screenshots/gradio_ES08885_aircraft.png) | ![Streamlit: ES08885](docs/screenshots/streamlit_ES08885_aircraft.png) |
| ![Gradio: ES11830](docs/screenshots/gradio_ES11830_harbour.png) | ![Streamlit: a clicked tile](docs/screenshots/streamlit_click_tile.png) |

## Experiments

Each script uses the caches, prints its numbers and writes to `outputs/analysis/`. The published copies are in `findings/`. Run them in this order, after the setup above:

```bash
python hybrid_sweep.py         # the hybrid weight in greedy walks
python geography.py            # same-place effect and region test (needs the 13-band step)
python zero_shot.py            # labels from sentences
python fragility.py            # re-saved JPEG tiles (~2 min; the others take under 1 min each)
python blind_check.py --compare    # agreement between the two sets of outlier verdicts
python report_figures.py       # the report's figures (needs the 13-band step)
```

### `multispectral.py`: NDVI and false colour

Reads each 13-band tile once and writes `locations.csv` (latitude and longitude of the tile's centre), the `ndvi_hist` and `ms_stats` features, and false-colour thumbnails (near-infrared, red and green shown as red, green and blue, so plants look red and water dark). The brightness scaling is the same for every tile. In these files band B8A comes last, after B12. `--force` rebuilds the results.

### `geography.py`: does similarity depend on place?

- **Same-place effect:** scores every feature again with neighbours closer than 25, 100 and 250 km ruled out. At 100 km the colour histogram falls from 68.2% to 53.5%, CLIP only from 86.4% to 82.7%.
- **Region test:** are PermanentCrop and HerbaceousVegetation confused more south of 45°N? The rule was fixed before any result (commit `0fbe040`). Result: not supported.
- `--only same-place` or `--only region` runs one part.

### `zero_shot.py`: labels from sentences

Writes one sentence per class and gives each tile the class whose sentence is closest in CLIP. The words and prompts were fixed before the first run (commit `59e3989`), and all five variants are reported. The main wording is right for 43.2% of tiles. With OpenAI's own prompts we get 46.2% against 49.4% in the CLIP paper, which fails our 3-point margin; the probable cause is image preparation (see the findings).

### `fragility.py`: small image changes

Saves 5,400 random tiles again as JPEG (quality 95 and 75) in a temporary folder and scores them again. CLIP loses more than the colour histogram, although the change is hard to see. The cached features are only read.

## Tests

78 tests in 11 files. Run them after the experiments above:

```bash
for t in tests/test_*.py; do python "$t" || echo "FAILED: $t"; done
```

They take about 2 minutes in total. Without the 13-band data, seven files pass in full (`test_analysis`, `test_apps`, `test_cli`, `test_fragility`, `test_grids`, `test_sweep`, `test_zero_shot`), while `test_core_extras`, `test_geography`, `test_multispectral` and `test_tour` stop at their first check that needs it. `test_zero_shot` needs `zero_shot.py` to have run first.

These messages are harmless: Hugging Face "unauthenticated requests", Streamlit "missing ScriptRunContext", and UMAP "n_jobs value -1 overridden to 1".

## Features and similarity

| Feature | Size | Similarity | What it captures |
|---|---|---|---|
| `avg_rgb` | 3 | Euclidean distance | average colour |
| `hist_joint` | 8×8×8 = 512 | cosine | joint colour histogram |
| `hist_concat` | 3×32 = 96 | cosine | separate R, G, B histograms |
| `lbp` | 256 | cosine | local texture (local binary patterns) |
| `hog` | 324 | cosine | edge directions (histogram of oriented gradients) |
| `veg_index` | 16 | cosine | histogram of Excess Green (2g − r − b), a "greenness" measure (no near-infrared band, so not NDVI) |
| `ndvi_hist` (13-band data) | 32 | cosine | histogram of NDVI = (B08 − B04) / (B08 + B04), real vegetation index from near-infrared and red |
| `ms_stats` (13-band data) | 26 | Euclidean distance | mean and standard deviation of each of the 13 bands, each standardised |
| `clip` | 512 | cosine | OpenAI CLIP ViT-B/32 image embedding, also used for text search |
| `hybrid` | n/a | w · colour + (1 − w) · CLIP | both similarities z-scored over the compared tiles before mixing, so neither dominates by scale |

Cosine similarity is computed on L2-normalised vectors. **Similarity scores are relative (useful for ranking), not probabilities.**

How well each feature's 10 nearest neighbours agree with the label (all 27,000 tiles; chance about 10%; this is a neighbour check, not a trained classifier): CLIP 86.4%, hist_concat 68.2%, LBP 67.8%, hist_joint 63.0%, avg_rgb 51.7%, HOG 43.0%, veg_index 31.9%; with the 13-band data, ms_stats 83.9% and ndvi_hist 65.4%. Part of every score comes from neighbours that are close on the ground; see `geography.py` below.

## Arrangements

"Similarity determines the order. Scanning patterns determine the arrangement." (Lecture 10). The two are independent controls:

- **Orderings** (which tile is 1st, 2nd, …): original, random (fixed seed), query (most similar to one tile first), greedy nearest-neighbour walk, CLIP text query, and a 2D layout (UMAP or PCA map snapped to the grid).
- **Scans** (which cell is 1st, 2nd, …): raster, zigzag (snake), spiral from the centre outward, Hilbert curve (a larger power-of-two curve clipped to any rows × cols).
- **Which tiles:** a stratified, random or first-N subset (up to 2,500 tiles for walks and layouts), or the top N over all 27,000 tiles for a query tile or text.

![Scan patterns on a 6×9 grid](docs/screenshots/scans_6x9.png)

## Findings

See [`findings/findings.md`](findings/findings.md) (also in both apps, below the findings tour) and the report. The report's figures and their captions are in [`findings/report_figures/`](findings/report_figures/captions.md).

## Known limitations

- **UMAP positions are not exactly reproducible across machines or first runs.** With the same seed, the first UMAP run on a fresh install (numba compiling its code for the first time) gave a different layout from later runs (numba loading its saved code). Tested again from a fresh clone in a new virtual environment (11 Dec 2026): PCA and t-SNE maps came out byte-for-byte identical, but the UMAP map did not. Only 26.3% of each tile's 10 map neighbours were the same, although the class structure matched (82.5% vs 83.0% same-class map neighbours). A second fresh clone (17 Dec 2026) again gave a different UMAP map, while all features, result tables and the PCA and t-SNE maps were identical. The only report figure this changes is Figure 9, which shows the UMAP layout. The cached map in `cache/maps/` is the reference. Read UMAP maps for coarse structure, not exact positions.
- EuroSAT gives one label per 64×64 tile, so tiles containing several land uses (a road through fields) genuinely resemble other classes.
- Labels cannot be verified from 64 px RGB images.
- A full 27,000 × 27,000 similarity matrix is not built (about 3 GB); grids use subsets.

## Credits

- **EuroSAT** (MIT licence):
  - Helber, P., Bischke, B., Dengel, A., Borth, D. (2019). EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing* 12(7), 2217–2226. doi:10.1109/JSTARS.2019.2918242
  - Helber, P., Bischke, B., Dengel, A. (2018). Introducing EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification. *IGARSS 2018*, pp. 204–207.
- **Copernicus Sentinel data:** the EuroSAT images contain modified Copernicus Sentinel-2 data, which the European Union provides free of charge under the Copernicus Sentinel data terms (free, full and open use, with attribution).
- **CLIP:** Radford et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. OpenAI weights loaded through **open_clip** (Ilharco et al., https://github.com/mlfoundations/open_clip) as `ViT-B-32-quickgelu`, verified against OpenAI's original `clip` package.
- **Grid layout idea:** RasterFairy (Mario Klingemann). This project snaps the map to the grid with `scipy.optimize.linear_sum_assignment` instead.
- **Maps:** scikit-learn (PCA, t-SNE), umap-learn (UMAP).
- **Course material:** Prof. Lakshmanan Nataraj's lectures and Coding Demos 01–07 (scan patterns, greedy walk, hybrid colour + CLIP similarity, text queries, caching and app structure follow the demos).
- **Aircraft streak explanation:** Heiselberg, H. (2019). Aircraft and Ship Velocity Determination in Sentinel-2 Multispectral Images. *Sensors* 19(13), 2873.

## AI use and collaboration

| Tool | How used | What was checked |
|---|---|---|
| Claude (claude.ai) | Read the brief and course material with me; suggested dataset options (Arnav chose EuroSAT); wrote the first versions of `prepare_dataset.py`, `config.py`, `extract_features.py`; explained code; helped draft observations; drafted the report, slides and video script | I ran everything myself, compared class counts to the official figures, spot-checked tiles, and reviewed every observation by looking at the images |
| Claude Code | Wrote and tested the analysis, 13-band, geography, zero-shot, grid, CLI and app code; drafted findings and this README; investigated problems (UMAP reproducibility, tie-breaking, CLIP activation); took screenshots | Automated tests (78), comparisons with brute-force and reference implementations, CLIP checked against OpenAI's original package; I used both apps and reviewed every figure and finding |

One error found along the way: CLIP was first loaded with the wrong activation function (GELU instead of QuickGELU), which lowered its scores. It was fixed, verified and every result was rerun (see the report).

**Collaborators:** none; this is individual work.

## Licence

Code: MIT, see [LICENSE](LICENSE). Dataset: MIT (Helber et al.), not redistributed here; images contain modified Copernicus Sentinel data.
