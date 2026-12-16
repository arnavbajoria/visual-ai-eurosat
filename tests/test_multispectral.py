"""
tests/test_multispectral.py  -  checks multispectral.py.

Needs the 13-band tiles and their caches (run multispectral.py first).
Run from the project folder:   python tests/test_multispectral.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the project folder

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

import extract_features as ef
import multispectral as ms
from config import FALSE_THUMBS_NPY, FEATURES, LOCATIONS_CSV, MS_FEATURES

META = ef.load_metadata()
SAMPLE = META.sample(60, random_state=1)


def tiny(nir, red):
    """A made-up 13-band tile with one NIR value and one red value everywhere."""
    bands = np.zeros((13, 64, 64), np.uint16)
    bands[7], bands[3] = nir, red
    return bands


def test_ndvi_by_hand():
    assert np.allclose(ms.ndvi(tiny(3000, 1000)), 0.5)
    assert np.allclose(ms.ndvi(tiny(1000, 3000)), -0.5)       # would wrap around in uint16
    assert np.allclose(ms.ndvi(tiny(60000, 20000)), 0.5)      # the sum would overflow uint16
    assert np.isnan(ms.ndvi(tiny(0, 0))).all()                # 0 / 0 is "missing", not an error
    assert ms.ndvi_hist(tiny(0, 0)).sum() == 0
    h = ms.ndvi_hist(tiny(3000, 0))                           # NDVI exactly 1 is counted (last bin)
    assert h[-1] == 64 * 64 and h.sum() == 64 * 64


def test_false_colour_by_hand():
    bands = np.zeros((13, 64, 64), np.uint16)
    bands[7], bands[3], bands[2] = 5000, 1375, 9000           # full, half, clipped
    assert ms.false_colour(bands)[0, 0].tolist() == [255, 128, 255]


def test_cached_features_match_the_files():
    """Recompute random tiles with a different reader (tifffile) and compare with the cache."""
    hist, stats = ef.load_feature("ndvi_hist"), ef.load_feature("ms_stats")
    thumbs = np.load(FALSE_THUMBS_NPY, mmap_mode="r")
    raw = []
    for i, row in SAMPLE.iterrows():
        a = np.moveaxis(tifffile.imread(ms.ms_path(row)), -1, 0)
        v = (a[7] - a[3].astype(float)) / (a[7] + a[3].astype(float))
        h = np.histogram(v, bins=32, range=(-1, 1))[0]
        assert np.allclose(hist[i], h / np.linalg.norm(h), atol=1e-6), row["id"]
        pic = Image.fromarray(ms.false_colour(a)).resize((32, 32), Image.BILINEAR)
        assert np.array_equal(thumbs[i], np.asarray(pic)), row["id"]
        raw.append(np.r_[a.mean(axis=(1, 2)), a.std(axis=(1, 2))])
    raw = np.array(raw)
    for c in range(26):                                       # standardising keeps a perfect line
        assert np.corrcoef(raw[:, c], stats[SAMPLE.index, c])[0, 1] > 0.99999, c
    assert np.allclose(stats.mean(axis=0), 0, atol=1e-3) and np.allclose(stats.std(axis=0), 1, atol=1e-3)


def test_tiles_are_the_same_scene_as_their_jpg():
    """Red, green, blue rebuilt from the bands must look like this tile's own JPG."""
    for _, row in SAMPLE.iterrows():
        bands = ms.read_tile(ms.ms_path(row))[0]
        rgb = np.clip(bands[[3, 2, 1]] / 2750 * 254 + 1, 1, 255).transpose(1, 2, 0)
        assert np.abs(rgb - ef.load_rgb(row["path"])).mean() < 8, row["id"]


def test_locations():
    places = pd.read_csv(LOCATIONS_CSV)
    assert list(places.columns) == ["id", "lat", "lon", "epsg"] and places["id"].equals(META["id"])
    assert places["lat"].between(27, 72).all() and places["lon"].between(-32, 45).all()
    # each UTM zone is 6 degrees wide: the zone in the EPSG code must agree with the longitude
    middle = (places["epsg"] - 32600) * 6 - 183
    assert ((places["lon"] - middle).abs() < 5).all()
    from pyproj import Transformer                            # second route for a few tiles
    import rasterio
    for i, row in SAMPLE.head(10).iterrows():
        with rasterio.open(ms.ms_path(row)) as f:
            b = f.bounds
        to_degrees = Transformer.from_crs(int(places.loc[i, "epsg"]), 4326, always_xy=True)
        lon, lat = to_degrees.transform((b.left + b.right) / 2, (b.top + b.bottom) / 2)
        assert abs(lon - places.loc[i, "lon"]) < 1e-5 and abs(lat - places.loc[i, "lat"]) < 1e-5


def test_cache_check_notices_changes():
    fp = ef.dataset_fingerprint(META)
    assert ms.is_cached(META, fp)
    assert not ms.is_cached(META, "other tiles")
    for key, setting, value in [("ndvi_hist", "bins", 16), ("false_colour", "size", 64)]:
        old = ms.SETTINGS[key][setting]
        ms.SETTINGS[key][setting] = value
        try:
            assert not ms.is_cached(META, fp), key
        finally:
            ms.SETTINGS[key][setting] = old


def test_original_features_are_untouched():
    assert len(FEATURES) == 7 and not set(FEATURES) & set(MS_FEATURES)


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for t in tests:
        start = time.time()
        t()
        print(f"PASS  {t.__name__}  ({time.time() - start:.1f} s)")
    print(f"All {len(tests)} tests passed.")
