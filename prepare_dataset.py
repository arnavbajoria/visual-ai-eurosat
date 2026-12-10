"""
prepare_dataset.py  -  Step 1 of the Visual Intelligence Studio pipeline.

What it does
  1. Downloads EuroSAT (RGB version, 27,000 Sentinel-2 satellite tiles, 64x64 px)
     into data/ if it is not already there, and checks the download's MD5
     fingerprint (the same safety check used in Coding Demo 06).
  2. Gives every tile a stable ID (ES00001 ... ES27000), sorted by class and then by
     file number, so the same tile always gets the same ID on any computer.
  3. Writes metadata.csv: one row per tile with its ID, class, file path and simple
     measurements (average red / green / blue, brightness, contrast).
  4. Saves 32x32 thumbnails of every tile into one file (cache/thumbs_32.npy) so the
     apps can draw large grids quickly without opening 27,000 files each time.

Run it from the project folder:
    python prepare_dataset.py

Dataset: Helber et al., EuroSAT (MIT licence). https://github.com/phelber/EuroSAT
"""

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = PROJECT_DIR / "cache"
ZIP_PATH = DATA_DIR / "EuroSAT_RGB.zip"

# (address, expected MD5 or None). Zenodo is the official host linked by the authors.
SOURCES = [
    ("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1",
     "f46e308c4d50d4bf32fedad2d3d62f3b"),
    ("https://huggingface.co/datasets/torchgeo/eurosat/resolve/"
     "c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip", None),
]

CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]
THUMB_SIZE = 32


# ---------------------------------------------------------------- download

def md5_of(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _progress(blocks, block_size, total):
    if total > 0:
        pct = min(100, blocks * block_size * 100 // total)
        print(f"\r  {pct}%", end="", flush=True)


def download_zip():
    """Download the ZIP to data/, trying each source until one passes its checks."""
    DATA_DIR.mkdir(exist_ok=True)
    for url, expected_md5 in SOURCES:
        part = ZIP_PATH.with_suffix(".zip.part")  # half-finished downloads never look complete
        try:
            print(f"Downloading EuroSAT (about 95 MB) from:\n  {url}")
            urllib.request.urlretrieve(url, part, _progress)
            print()
            if expected_md5 and md5_of(part) != expected_md5:
                raise RuntimeError("file is incomplete or damaged (MD5 mismatch)")
            part.replace(ZIP_PATH)
            return
        except Exception as err:
            print(f"\n  Failed: {err}. Trying the next source...")
        finally:
            part.unlink(missing_ok=True)
    sys.exit(
        "Could not download EuroSAT automatically.\n"
        "Download EuroSAT_RGB.zip by hand from https://zenodo.org/records/7711810,\n"
        f"put it at {ZIP_PATH}, and run this script again."
    )


def ensure_images():
    """Make sure the tiles are unzipped in data/raw. Safe to run again and again."""
    if RAW_DIR.exists() and any(RAW_DIR.rglob("*.jpg")):
        print("Images already in data/raw - skipping download.")
        return

    if ZIP_PATH.exists():
        try:
            with zipfile.ZipFile(ZIP_PATH) as zf:
                if zf.testzip() is not None:
                    raise zipfile.BadZipFile("damaged entry")
        except zipfile.BadZipFile:
            print("The existing ZIP is damaged - downloading it again.")
            ZIP_PATH.unlink()

    if not ZIP_PATH.exists():
        download_zip()

    print("Unzipping...")
    if RAW_DIR.exists():
        shutil.rmtree(RAW_DIR)  # clear any half-finished earlier unzip
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(RAW_DIR)
    print("Done.")


# ---------------------------------------------------------------- index the tiles

def find_images():
    """Return a sorted list of (class_name, file_path) for every tile."""
    items = []
    for path in RAW_DIR.rglob("*.jpg"):
        cls = path.parent.name
        if cls in CLASSES and not path.name.startswith("._"):  # skip macOS junk files
            items.append((cls, path))

    def sort_key(item):
        cls, path = item
        tail = path.stem.split("_")[-1]  # "Forest_123" -> "123"
        number = int(tail) if tail.isdigit() else 10**9
        return (CLASSES.index(cls), number, path.name)

    items.sort(key=sort_key)
    return items


def build_metadata_and_thumbnails(items):
    rows, thumbs, skipped = [], [], []

    for cls, path in items:
        try:
            with Image.open(path) as im:
                img = im.convert("RGB")
        except Exception as err:  # an unreadable file is reported, not fatal
            skipped.append((path.name, str(err)))
            continue

        arr = np.asarray(img)
        mean_rgb = arr.reshape(-1, 3).mean(axis=0)
        gray = arr.mean(axis=2)
        i = len(rows)
        rows.append({
            "id": f"ES{i + 1:05d}",
            "index": i,  # row number in every cached .npy file
            "class": cls,
            "class_idx": CLASSES.index(cls),
            "file": path.name,
            "path": path.relative_to(PROJECT_DIR).as_posix(),
            "width": img.width,
            "height": img.height,
            "mean_r": round(float(mean_rgb[0]), 2),
            "mean_g": round(float(mean_rgb[1]), 2),
            "mean_b": round(float(mean_rgb[2]), 2),
            "brightness": round(float(gray.mean()), 2),
            "contrast": round(float(gray.std()), 2),
        })
        thumbs.append(np.asarray(img.resize((THUMB_SIZE, THUMB_SIZE), Image.BILINEAR)))

        if len(rows) % 2000 == 0:
            print(f"  processed {len(rows):,} / {len(items):,}")

    thumbs = np.stack(thumbs).astype(np.uint8) if thumbs else np.zeros((0, THUMB_SIZE, THUMB_SIZE, 3), np.uint8)
    return pd.DataFrame(rows), thumbs, skipped


def main():
    ensure_images()

    items = find_images()
    if not items:
        sys.exit("No EuroSAT images found in data/raw. Delete the data folder and run again.")
    print(f"Found {len(items):,} tiles.")

    meta, thumbs, skipped = build_metadata_and_thumbnails(items)

    CACHE_DIR.mkdir(exist_ok=True)
    meta.to_csv(PROJECT_DIR / "metadata.csv", index=False)
    np.save(CACHE_DIR / f"thumbs_{THUMB_SIZE}.npy", thumbs)

    # Self-checks: if any of these fail, something is wrong and the script says so.
    assert len(meta) == len(thumbs), "metadata and thumbnails are out of step"
    assert meta["id"].is_unique, "duplicate IDs"
    assert meta["path"].is_unique, "the same file was indexed twice"

    print("\nSaved metadata.csv and cache/thumbs_32.npy")
    if skipped:
        print(f"\nWARNING: skipped {len(skipped)} unreadable file(s):")
        for name, err in skipped[:10]:
            print(f"  {name}: {err}")
    print("\nTiles per class:")
    print(meta["class"].value_counts().reindex(CLASSES, fill_value=0).to_string())
    print(f"\nTotal: {len(meta):,} tiles")


if __name__ == "__main__":
    main()
