"""
multispectral.py  -  locations, NDVI and false colour from the 13-band version of EuroSAT.

The RGB tiles show what our eyes see. The multispectral (MS) version holds the same 27,000 tiles
with all 13 Sentinel-2 bands, including near-infrared (NIR), plus each tile's place on the map.

One pass over the 13-band files makes:
  locations.csv                  id, lat, lon, epsg of each tile's centre
  cache/features/ndvi_hist.npy   32-bin histogram of per-pixel NDVI over [-1, 1]
  cache/features/ms_stats.npy    mean and standard deviation of each band (26 numbers, standardised)
  cache/thumbs_false_32.npy      false-colour thumbnails: NIR, red, green shown as R, G, B

Setup (optional 2.1 GB download; everything else in the project works without it):
  1. https://zenodo.org/records/7711810 -> EuroSAT_MS.zip  (MD5 091174add3c8e680a49244acf185b9f0)
  2. unzip it into data/raw_ms/
  3. python multispectral.py            (--force rebuilds even if cached)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from config import FALSE_THUMBS_NPY, LOCATIONS_CSV, MS_DIR, MS_FEATURES
from extract_features import (cache_is_valid, dataset_fingerprint, l2_normalise, load_metadata,
                              read_manifest, save_feature)

# Order of the bands inside the files. B8A comes LAST, not after B08 (checked on the data:
# position 13 correlates 0.98 with B08, position 9 only 0.74).
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B10", "B11", "B12", "B8A"]
GREEN, RED, NIR = BANDS.index("B03"), BANDS.index("B04"), BANDS.index("B08")

# False colour: value 0 -> black, the maximum below -> full brightness, brighter values are clipped.
# The same scaling for every tile, so tiles can be compared. Red and green use the 0-2750 range of
# the official RGB version; NIR is brighter (35% of pixels exceed 2750, only 0.7% exceed 5000).
FALSE_COLOUR = [(NIR, 5000), (RED, 2750), (GREEN, 2750)]     # shown as R, G, B
THUMB_SIZE = 32
NDVI_BINS = 32

# Stored with each cached result; a changed setting makes the old cache invalid.
SETTINGS = {
    "ndvi_hist": {"bins": NDVI_BINS, "range": [-1, 1]},
    "ms_stats": {"bands": BANDS, "stats": ["mean", "std"], "standardised": True},
    "false_colour": {"channels": [[BANDS[b], top] for b, top in FALSE_COLOUR], "size": THUMB_SIZE},
}


def ms_path(row):
    """The 13-band file of one metadata row: same class folder and name as the JPG, but .tif."""
    return MS_DIR / row["class"] / (Path(row["path"]).stem + ".tif")


def read_tile(path):
    """Returns (bands, lat, lon, epsg): bands has shape (13, 64, 64); lat/lon is the tile's centre."""
    import rasterio
    from rasterio.warp import transform
    with rasterio.open(path) as f:
        x, y = f.transform * (f.width / 2, f.height / 2)     # centre in map metres (UTM)
        lon, lat = transform(f.crs, "EPSG:4326", [x], [y])
        return f.read(), lat[0], lon[0], f.crs.to_epsg()


def ndvi(bands):
    """Per-pixel NDVI = (NIR - red) / (NIR + red), between -1 and 1. Plants reflect near-infrared
    and absorb red, so they score high; water scores below 0. A pixel where both are 0 is NaN."""
    nir, red = bands[NIR].astype(np.float64), bands[RED].astype(np.float64)   # no uint16 wrap-around
    total = nir + red
    return np.divide(nir - red, total, out=np.full(total.shape, np.nan), where=total > 0)


def ndvi_hist(bands, bins=NDVI_BINS):
    v = ndvi(bands)
    return np.histogram(v[np.isfinite(v)], bins=bins, range=(-1, 1))[0].astype(np.float32)


def band_stats(bands):
    """The 13 band means followed by the 13 band standard deviations."""
    x = bands.reshape(len(BANDS), -1).astype(np.float64)
    return np.concatenate([x.mean(axis=1), x.std(axis=1)])


def standardise(x):
    """Give every column mean 0 and spread 1, so bright bands do not outweigh dim ones."""
    spread = x.std(axis=0)
    return ((x - x.mean(axis=0)) / np.where(spread > 0, spread, 1)).astype(np.float32)


def false_colour(bands):
    """(64, 64, 3) picture with NIR, red, green shown as red, green, blue: plants look red."""
    channels = [np.clip(bands[b] / top, 0, 1) for b, top in FALSE_COLOUR]
    return (np.stack(channels, axis=-1) * 255).round().astype(np.uint8)


# ---------------------------------------------------------------- cache checks

def thumbs_stamp(fingerprint):
    return {"fingerprint": fingerprint, **SETTINGS["false_colour"]}


def is_cached(meta, fingerprint):
    """True only if every output exists and was made from these tiles with these settings."""
    manifest = read_manifest()
    for name in MS_FEATURES:
        if not cache_is_valid(name, manifest, fingerprint, len(meta)):
            return False
        if manifest[name].get("settings") != SETTINGS[name]:
            return False
    try:
        stamp = json.loads(FALSE_THUMBS_NPY.with_suffix(".json").read_text())
        thumbs = np.load(FALSE_THUMBS_NPY, mmap_mode="r")
        places = pd.read_csv(LOCATIONS_CSV)
        return (stamp == thumbs_stamp(fingerprint) and len(thumbs) == len(meta)
                and list(places.columns) == ["id", "lat", "lon", "epsg"]
                and places["id"].equals(meta["id"]) and bool(places.notna().all().all()))
    except (OSError, ValueError):
        return False                                         # missing or unreadable: rebuild


def build(meta, fingerprint):
    places, hists, stats, thumbs = [], [], [], []
    start = time.time()
    for i, row in meta.iterrows():
        bands, lat, lon, epsg = read_tile(ms_path(row))
        assert bands.shape == (13, 64, 64), f"{row['id']}: unexpected shape {bands.shape}"
        places.append({"id": row["id"], "lat": round(lat, 6), "lon": round(lon, 6), "epsg": epsg})
        hists.append(ndvi_hist(bands))
        stats.append(band_stats(bands))
        picture = Image.fromarray(false_colour(bands))
        thumbs.append(np.asarray(picture.resize((THUMB_SIZE, THUMB_SIZE), Image.BILINEAR)))
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1:,} / {len(meta):,} tiles ({time.time() - start:.0f} s)")

    manifest = read_manifest()
    features = {"ndvi_hist": l2_normalise(np.stack(hists)), "ms_stats": standardise(np.stack(stats))}
    for name, arr in features.items():
        save_feature(name, arr, manifest, fingerprint, {"settings": SETTINGS[name]})
        print(f"  saved {name}: {arr.shape}")
    np.save(FALSE_THUMBS_NPY, np.stack(thumbs))
    FALSE_THUMBS_NPY.with_suffix(".json").write_text(json.dumps(thumbs_stamp(fingerprint), indent=2))
    pd.DataFrame(places).to_csv(LOCATIONS_CSV, index=False)
    print(f"  saved {FALSE_THUMBS_NPY.name} and {LOCATIONS_CSV.name}")


def main():
    ap = argparse.ArgumentParser(description="Locations, NDVI and false colour from the 13-band tiles.")
    ap.add_argument("--force", action="store_true", help="rebuild even if cached")
    args = ap.parse_args()
    meta = load_metadata()
    fingerprint = dataset_fingerprint(meta)

    if not args.force and is_cached(meta, fingerprint):
        print("Multispectral results: cached - nothing to rebuild")
    else:
        missing = sum(not ms_path(row).exists() for _, row in meta.iterrows())
        if missing:
            sys.exit(f"{missing:,} of {len(meta):,} 13-band tiles are missing from {MS_DIR}.\n"
                     "See the setup steps at the top of multispectral.py.")
        print(f"Reading {len(meta):,} tiles with 13 bands each")
        build(meta, fingerprint)

    from visual_analysis import get_neighbours, same_class_share
    labels = meta["class_idx"].to_numpy()
    print("\nSame-class share of the 10 nearest neighbours, all tiles (chance ~10%):")
    for name in [*MS_FEATURES, "veg_index", "clip"]:
        print(f"  {name:10s} {same_class_share(labels, get_neighbours(name)[0]):6.1%}")


if __name__ == "__main__":
    main()
