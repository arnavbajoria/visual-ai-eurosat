# Visual Intelligence Studio: EuroSAT Visual Explorer

An interactive explorer for 27,000 Sentinel-2 satellite tiles: arrange them into grids by similarity, click a tile to see its nearest neighbours, search by text with CLIP, and look at where features agree and disagree with the land-use labels.

- **Student:** Arnav Bajoria, student ID [fill in]
- **Course:** Visual AI (DATA434/CS434), Prof. Lakshmanan Nataraj, mini project "Visual Intelligence Studio"
- **Report:** TODO link
- **Video (about 3 min):** TODO YouTube link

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
| `visual_ai_core.py` | Shared logic used by all three front ends |
| `native_python.py` | Command-line front end |
| `app_gradio.py`, `app_streamlit.py` | The two web apps (local only) |
| `findings/` | Findings text, before/after images, the outlier-sorting table |
| `tests/` | Automated tests |

The apps and the CLI only **load** cached features; nothing is re-extracted when they start.

## Dataset

- **EuroSAT (RGB version)**, Helber et al. 27,000 Sentinel-2 tiles, 64×64 px, 10 land-use classes:
  AnnualCrop 3000, Forest 3000, HerbaceousVegetation 3000, Highway 2500, Industrial 2500, Pasture 2000, PermanentCrop 2500, Residential 3000, River 2500, SeaLake 3000.
- **Source:** https://zenodo.org/records/7711810 (`EuroSAT_RGB.zip`, 94.7 MB, MD5 `f46e308c4d50d4bf32fedad2d3d62f3b`). Project page: https://github.com/phelber/EuroSAT
- **Licence:** MIT (EuroSAT, Helber et al.). The images are Copernicus Sentinel-2 data; see Credits.
- **Download:** automatic. `prepare_dataset.py` downloads the zip into `data/` and checks its MD5. If the download fails, download the zip by hand from the Zenodo link and put it at `data/EuroSAT_RGB.zip`, then rerun.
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

Both apps run only on your own computer (no public share link). Build a grid, click any tile (or type an id such as ES08885) to see its details and its 10 nearest neighbours. The chosen tile is outlined in orange and its neighbours in blue.

| Gradio | Streamlit |
|---|---|
| ![Gradio: ES08885](docs/screenshots/gradio_ES08885_aircraft.png) | ![Streamlit: ES08885](docs/screenshots/streamlit_ES08885_aircraft.png) |
| ![Gradio: ES11830](docs/screenshots/gradio_ES11830_harbour.png) | ![Streamlit: a clicked tile](docs/screenshots/streamlit_click_tile.png) |

**Tests:** `python tests/test_analysis.py` (likewise `test_grids.py`, `test_cli.py`, `test_apps.py`, `test_sweep.py`).

**Hybrid-weight experiment:** `python hybrid_sweep.py` (about 1 s; writes `outputs/analysis/hybrid_sweep*`).

## Features and similarity

| Feature | Size | Similarity | What it captures |
|---|---|---|---|
| `avg_rgb` | 3 | Euclidean distance | average colour |
| `hist_joint` | 8×8×8 = 512 | cosine | joint colour histogram |
| `hist_concat` | 3×32 = 96 | cosine | separate R, G, B histograms |
| `lbp` | 256 | cosine | local texture (local binary patterns) |
| `hog` | 324 | cosine | edge directions (histogram of oriented gradients) |
| `veg_index` | 16 | cosine | histogram of Excess Green (2g − r − b), a "greenness" measure (no near-infrared band, so not NDVI) |
| `clip` | 512 | cosine | OpenAI CLIP ViT-B/32 image embedding, also used for text search |
| `hybrid` | n/a | w · colour + (1 − w) · CLIP | both similarities z-scored over the compared tiles before mixing, so neither dominates by scale |

Cosine similarity is computed on L2-normalised vectors. **Similarity scores are relative (useful for ranking), not probabilities.**

How well each feature's 10 nearest neighbours agree with the label (all 27,000 tiles; chance about 10%; this is a neighbour check, not a trained classifier): CLIP 86.4%, hist_concat 68.2%, LBP 67.8%, hist_joint 63.0%, avg_rgb 51.7%, HOG 43.0%, veg_index 31.9%.

## Arrangements

"Similarity determines the order. Scanning patterns determine the arrangement." (Lecture 10). The two are independent controls:

- **Orderings** (which tile is 1st, 2nd, …): original, random (fixed seed), query (most similar to one tile first), greedy nearest-neighbour walk, CLIP text query, and a 2D layout (UMAP or PCA map snapped to the grid).
- **Scans** (which cell is 1st, 2nd, …): raster, zigzag (snake), spiral from the centre outward, Hilbert curve (a larger power-of-two curve clipped to any rows × cols).
- **Which tiles:** a stratified, random or first-N subset (up to 2,500 tiles for walks and layouts), or the top N over all 27,000 tiles for a query tile or text.

![Scan patterns on a 6×9 grid](docs/screenshots/scans_6x9.png)

## Findings

See [`findings/findings.md`](findings/findings.md) (also shown in the apps' Findings tab) and the report.

## Known limitations

- **UMAP positions are not exactly reproducible across machines or first runs.** With the same seed, the first UMAP run on a fresh install (numba compiling its code for the first time) gave a different layout from later runs (numba loading its saved code). Tested again from a fresh clone in a new virtual environment (11 Dec 2026): PCA and t-SNE maps came out byte-for-byte identical, but the UMAP map did not. Only 26.3% of each tile's 10 map neighbours were the same, although the class structure matched (82.5% vs 83.0% same-class map neighbours). The cached map in `cache/maps/` is the reference. Read UMAP maps for coarse structure, not exact positions.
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

## AI use

| Tool | How used | What was checked |
|---|---|---|
| Claude (claude.ai) | Read the brief and course material with me; chose the dataset; wrote the first versions of `prepare_dataset.py`, `config.py`, `extract_features.py`; explained code; helped draft observations | I ran everything myself, compared class counts to the official figures, spot-checked tiles, and reviewed every observation by looking at the images |
| Claude Code | Wrote and tested the analysis, grid, CLI and app code; investigated problems (UMAP reproducibility, tie-breaking, CLIP activation); took screenshots | Automated tests (44), comparisons with brute-force and reference implementations, CLIP checked against OpenAI's original package; I used both apps and reviewed every figure and finding |

One error found along the way: CLIP was first loaded with the wrong activation function (GELU instead of QuickGELU), which lowered its scores. It was fixed, verified and every result was rerun (see the report).

## Licence

Code: MIT, see [LICENSE](LICENSE). Dataset: MIT (Helber et al.), not redistributed here; images contain modified Copernicus Sentinel data.
