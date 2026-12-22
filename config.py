"""
config.py  -  one place for every path and setting the project shares.

Every other script imports from here, so if a folder name ever changes, it changes once.
(Same idea as config.py in the professor's Coding Demo 06.)
"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = PROJECT_DIR / "cache"
FEATURE_DIR = CACHE_DIR / "features"
OUTPUT_DIR = PROJECT_DIR / "outputs"
METADATA_CSV = PROJECT_DIR / "metadata.csv"
THUMBS_NPY = CACHE_DIR / "thumbs_32.npy"
MANIFEST_JSON = FEATURE_DIR / "manifest.json"
MS_DIR = DATA_DIR / "raw_ms" / "EuroSAT_MS"           # 13-band tiles (optional download, see multispectral.py)
LOCATIONS_CSV = PROJECT_DIR / "locations.csv"
FALSE_THUMBS_NPY = CACHE_DIR / "thumbs_false_32.npy"

CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]

# CLIP model: OpenAI's ViT-B/32 weights (the model used throughout the course),
# loaded through OpenCLIP because it installs with plain pip.
# OpenAI's ViT-B/32 was trained with the QuickGELU activation. In open_clip the plain "ViT-B-32"
# config uses ordinary GELU, so the OpenAI weights must be loaded as "ViT-B-32-quickgelu"
# (fixed 10 Dec; the first cache used "ViT-B-32" and gave slightly different embeddings).
CLIP_MODEL = "ViT-B-32-quickgelu"
CLIP_PRETRAINED = "openai"

# Every feature the project can extract.
#   metric "cosine":    vectors are stored L2-normalised, similarity = dot product
#   metric "euclidean": similarity is derived from straight-line distance
FEATURES = {
    "avg_rgb": {
        "label": "Average colour (RGB)",
        "metric": "euclidean",
        "about": "3 numbers: the mean red, green and blue of the tile (Lectures 7-8).",
    },
    "hist_joint": {
        "label": "Joint RGB histogram 8x8x8",
        "metric": "cosine",
        "about": "512 bins counting every (R,G,B) combination (Lectures 3 and 5).",
    },
    "hist_concat": {
        "label": "Concatenated RGB histogram 3x32",
        "metric": "cosine",
        "about": "Three separate 32-bin channel histograms joined end to end (Coding Demo 07).",
    },
    "lbp": {
        "label": "Texture (Local Binary Patterns)",
        "metric": "cosine",
        "about": "256-bin histogram of local texture codes on the grey image (Lecture 2).",
    },
    "hog": {
        "label": "Edges & shape (HOG)",
        "metric": "cosine",
        "about": "324 numbers: histograms of edge directions in a 4x4 grid of cells (named in the brief).",
    },
    "veg_index": {
        "label": "Vegetation index (Excess Green)",
        "metric": "cosine",
        "about": "16-bin histogram of per-pixel greenness ExG = 2g - r - b (remote-sensing idea, RGB only).",
    },
    "clip": {
        "label": "CLIP ViT-B/32 embedding",
        "metric": "cosine",
        "about": "512-number learned embedding from OpenAI CLIP (Lectures 4-6, Demos 04-07).",
    },
}

# Features that need the 13-band version of EuroSAT (built by multispectral.py). Kept in their own
# list so that everything else still works without the extra 2 GB download.
MS_FEATURES = {
    "ndvi_hist": {
        "label": "NDVI histogram (near-infrared)",
        "metric": "cosine",
        "about": "32-bin histogram of per-pixel NDVI = (B08 - B04) / (B08 + B04) over [-1, 1].",
    },
    "ms_stats": {
        "label": "13-band means and spreads",
        "metric": "euclidean",
        "about": "26 numbers: mean and standard deviation of each of the 13 bands, each standardised.",
    },
}
ALL_FEATURES = {**FEATURES, **MS_FEATURES}


def script_that_builds(name):
    """Which script makes a feature: used in "missing from the cache" error messages."""
    return "multispectral.py" if name in MS_FEATURES else "extract_features.py"

FEATURE_VERSION = 1  # bump if a feature's definition changes, so old caches are rebuilt
