"""
extract_features.py  -  Step 2: turn every tile into feature vectors and cache them.

A feature vector is a list of numbers that describes an image, so a computer can
compare images by comparing numbers. We build seven, from simple to learned:

  avg_rgb      3 numbers    average colour                      (Lectures 7-8)
  hist_joint   512 numbers  joint 8x8x8 RGB colour histogram     (Lectures 3, 5)
  hist_concat  96 numbers   three 32-bin channel histograms      (Coding Demo 07)
  lbp          256 numbers  texture: Local Binary Patterns       (Lecture 2)
  hog          324 numbers  edges & shape: HOG                   (named in the brief)
  veg_index    16 numbers   greenness: Excess Green histogram    (remote sensing, RGB only)
  clip         512 numbers  CLIP ViT-B/32 learned embedding      (Lectures 4-6)

Each is saved to cache/features/<name>.npy (row i = tile with index i in metadata.csv),
plus cache/features/manifest.json recording how and for which tiles it was made.
Next time, a feature whose cache still matches is loaded instead of recomputed
(the brief: "load cached outputs rather than repeat expensive feature extraction").

Usage (from the project folder, with the virtual environment active):
    python extract_features.py                 # everything (CLIP takes a few minutes)
    python extract_features.py --only hist_joint lbp
    python extract_features.py --force         # rebuild even if cached
    python extract_features.py --no-check      # skip the quick quality check
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image

from config import (ALL_FEATURES, CLIP_MODEL, CLIP_PRETRAINED, FEATURE_DIR, FEATURE_VERSION,
                    FEATURES, MANIFEST_JSON, METADATA_CSV, PROJECT_DIR, script_that_builds)


# ---------------------------------------------------------------- loading

def load_metadata():
    if not METADATA_CSV.exists():
        sys.exit("metadata.csv not found. Run:  python prepare_dataset.py")
    meta = pd.read_csv(METADATA_CSV)
    if not (meta["index"].to_numpy() == np.arange(len(meta))).all():
        sys.exit("metadata.csv 'index' column is not 0..N-1. Re-run prepare_dataset.py.")
    return meta


def dataset_fingerprint(meta):
    """Short fingerprint of exactly which tiles, in which order, the features describe."""
    text = "\n".join(meta["id"] + "|" + meta["path"])
    return hashlib.md5(text.encode()).hexdigest()


def load_rgb(rel_path):
    with Image.open(PROJECT_DIR / rel_path) as im:
        return np.asarray(im.convert("RGB"))


# ---------------------------------------------------------------- handcrafted features

def avg_rgb(img):
    return img.reshape(-1, 3).mean(axis=0) / 255.0            # 3 values in 0..1


def hist_joint(img, bins=8):
    # Each channel 0-255 is cut into 8 ranges; count pixels in each of the 8*8*8 = 512 boxes.
    q = (img.astype(np.int32) * bins) // 256                   # bin number 0..7 per channel
    codes = q[..., 0] * bins * bins + q[..., 1] * bins + q[..., 2]
    return np.bincount(codes.ravel(), minlength=bins ** 3).astype(np.float32)


def hist_concat(img, bins=32):
    # Demo 07 style: a separate 32-bin histogram per channel, joined end to end.
    return np.concatenate([
        np.bincount((img[..., c].astype(np.int32) * bins // 256).ravel(), minlength=bins)
        for c in range(3)
    ]).astype(np.float32)


def lbp(img):
    # Local Binary Pattern: compare each pixel with its 8 neighbours (1 if neighbour >= centre),
    # read the 8 answers as a binary number 0-255, then histogram those codes.
    g = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    c = g[1:-1, 1:-1]
    neighbours = [g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:],
                  g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2]]
    code = np.zeros(c.shape, dtype=np.int32)
    for bit, n in enumerate(neighbours):
        code |= (n >= c).astype(np.int32) << bit
    return np.bincount(code.ravel(), minlength=256).astype(np.float32)


def hog(img):
    # Histogram of Oriented Gradients: split the grey 64x64 tile into a 4x4 grid of 16x16 cells,
    # and in each cell count how strongly edges point in each of 9 directions.
    # Lines such as roads, rivers and field boundaries produce strong, consistent directions.
    from skimage.feature import hog as skimage_hog
    g = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return skimage_hog(g, orientations=9, pixels_per_cell=(16, 16),
                       cells_per_block=(2, 2), block_norm="L2-Hys").astype(np.float32)


def veg_index(img, bins=16, lo=-0.5, hi=1.0):
    # Excess Green (ExG), a classic vegetation index that needs only RGB:
    #   r, g, b = each channel's share of the pixel's total brightness,  ExG = 2g - r - b.
    # Green plants score high, bare soil, roads, roofs and water score low.
    # True NDVI needs near-infrared, which the RGB version of EuroSAT does not have.
    x = img.astype(np.float32)
    total = x.sum(axis=2) + 1e-6
    r, g, b = x[..., 0] / total, x[..., 1] / total, x[..., 2] / total
    exg = np.clip(2 * g - r - b, lo, hi - 1e-6)
    return np.histogram(exg, bins=bins, range=(lo, hi))[0].astype(np.float32)


HANDCRAFTED = {"avg_rgb": avg_rgb, "hist_joint": hist_joint, "hist_concat": hist_concat,
               "lbp": lbp, "hog": hog, "veg_index": veg_index}


def l2_normalise(x):
    """Scale every row to length 1 so that cosine similarity = dot product.

    A row of all zeros (e.g. HOG of a perfectly flat tile with no edges) has no
    direction, so it is given the same fixed 'nothing here' direction. All such tiles
    then count as similar to each other, and nothing divides by zero."""
    x = np.asarray(x, dtype=np.float32).copy()
    norms = np.linalg.norm(x, axis=1)
    empty = norms < 1e-12
    if empty.any():
        x[empty] = 1.0
        norms[empty] = np.sqrt(x.shape[1])
    return (x / norms[:, None]).astype(np.float32)


def extract_handcrafted(meta, names):
    out = {n: [] for n in names}
    start = time.time()
    for i, rel in enumerate(meta["path"]):
        img = load_rgb(rel)
        for n in names:
            out[n].append(HANDCRAFTED[n](img))
        if (i + 1) % 5000 == 0:
            print(f"  handcrafted: {i + 1:,} / {len(meta):,} tiles")
    print(f"  handcrafted features done in {time.time() - start:.0f} s")
    result = {}
    for n in names:
        arr = np.stack(out[n]).astype(np.float32)
        result[n] = l2_normalise(arr) if FEATURES[n]["metric"] == "cosine" else arr
    return result


# ---------------------------------------------------------------- CLIP

def pick_device(requested="auto"):
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"                                           # Apple-silicon GPU
    return "cpu"


def load_clip(device="auto", pretrained=CLIP_PRETRAINED):
    import open_clip
    device = pick_device(device)
    if pretrained in (None, "", "none"):     # test mode only: untrained model, no download
        pretrained = None
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL, pretrained=pretrained, device=device)
    model.eval()
    if pretrained == "openai":      # guard: OpenAI weights only behave as trained with QuickGELU
        act = type(model.visual.transformer.resblocks[0].mlp.gelu).__name__
        assert act == "QuickGELU", f"OpenAI CLIP weights loaded into a {act} network; use a -quickgelu model"
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
    return model, preprocess, tokenizer, device


def extract_clip(meta, device="auto", batch_size=64, pretrained=CLIP_PRETRAINED):
    import torch
    print(f"  loading CLIP {CLIP_MODEL} ({pretrained}) - first run downloads ~600 MB of weights...")
    model, preprocess, _, device = load_clip(device, pretrained)
    print(f"  running on: {device}")
    vectors, start = [], time.time()
    paths = meta["path"].tolist()
    with torch.inference_mode():
        for s in range(0, len(paths), batch_size):
            batch = torch.stack([
                preprocess(Image.open(PROJECT_DIR / p).convert("RGB")) for p in paths[s:s + batch_size]
            ]).to(device)
            feats = model.encode_image(batch).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            vectors.append(feats.cpu().numpy())
            done = min(s + batch_size, len(paths))
            if done % (batch_size * 40) < batch_size or done == len(paths):
                rate = done / max(time.time() - start, 1e-6)
                left = (len(paths) - done) / max(rate, 1e-6)
                print(f"  clip: {done:,} / {len(paths):,} tiles  (~{left / 60:.1f} min left)")
    return np.concatenate(vectors).astype(np.float32)


# ---------------------------------------------------------------- cache bookkeeping

def read_manifest():
    if MANIFEST_JSON.exists():
        try:
            return json.loads(MANIFEST_JSON.read_text())
        except json.JSONDecodeError:
            pass
    return {}


def cache_is_valid(name, manifest, fingerprint, n, pretrained=CLIP_PRETRAINED):
    entry = manifest.get(name)
    path = FEATURE_DIR / f"{name}.npy"
    if not entry or not path.exists():
        return False
    if entry.get("fingerprint") != fingerprint or entry.get("version") != FEATURE_VERSION:
        return False
    if name == "clip" and entry.get("model") != f"{CLIP_MODEL}/{pretrained}":
        return False
    try:
        arr = np.load(path, mmap_mode="r")
    except Exception:
        return False
    return arr.shape[0] == n


def save_feature(name, arr, manifest, fingerprint, extra=None):
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    assert np.isfinite(arr).all(), f"{name}: contains NaN or infinite values"
    if ALL_FEATURES[name]["metric"] == "cosine":
        norms = np.linalg.norm(arr, axis=1)
        assert np.allclose(norms, 1, atol=1e-3), f"{name}: vectors are not unit length"
    tmp = FEATURE_DIR / f"{name}.tmp.npy"
    np.save(tmp, arr)
    tmp.replace(FEATURE_DIR / f"{name}.npy")                  # never leaves a half-written file
    manifest[name] = {"shape": list(arr.shape), "metric": ALL_FEATURES[name]["metric"],
                      "fingerprint": fingerprint, "version": FEATURE_VERSION,
                      "created": datetime.now().isoformat(timespec="seconds"), **(extra or {})}
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2))


def load_feature(name):
    """Used by later scripts and the apps: returns the cached array for one feature."""
    path = FEATURE_DIR / f"{name}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run:  python {script_that_builds(name)}")
    return np.load(path)


# ---------------------------------------------------------------- quick quality check

def similarity_to(name, feats, q):
    """Similarity of each query tile (rows) to every tile (columns): shape (len(q), N)."""
    if FEATURES[name]["metric"] == "cosine":
        return feats[q] @ feats.T
    d = np.linalg.norm(feats[None, :, :] - feats[q][:, None, :], axis=2)
    return -d                                                  # closer = larger


def quality_check(meta, names, sample=1000, k=10, seed=0):
    """For random query tiles, what share of the 10 most similar tiles have the same class?"""
    labels = meta["class_idx"].to_numpy()
    q = np.random.default_rng(seed).choice(len(meta), size=min(sample, len(meta)), replace=False)
    chance = (np.bincount(labels) / len(labels)) @ (np.bincount(labels) / len(labels))
    print(f"\nQuick check: same-class share among top-{k} neighbours "
          f"({len(q)} random queries; random guessing ~ {chance:.0%})")
    for name in names:
        feats = load_feature(name)
        sims = similarity_to(name, feats, q)
        sims[np.arange(len(q)), q] = -np.inf                   # don't count the tile itself
        top = np.argpartition(-sims, k, axis=1)[:, :k]
        score = (labels[top] == labels[q][:, None]).mean()
        print(f"  {name:12s} {score:6.1%}   {FEATURES[name]['label']}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Extract and cache image features.")
    ap.add_argument("--only", nargs="+", choices=list(FEATURES), help="extract just these")
    ap.add_argument("--force", action="store_true", help="ignore existing caches")
    ap.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--no-check", action="store_true", help="skip the quality check")
    ap.add_argument("--clip-pretrained", default=CLIP_PRETRAINED, help=argparse.SUPPRESS)
    args = ap.parse_args()

    meta = load_metadata()
    fp = dataset_fingerprint(meta)
    manifest = read_manifest()
    wanted = args.only or list(FEATURES)
    print(f"{len(meta):,} tiles. Features requested: {', '.join(wanted)}")

    todo = [n for n in wanted
            if args.force or not cache_is_valid(n, manifest, fp, len(meta), args.clip_pretrained)]
    for n in wanted:
        if n not in todo:
            print(f"  {n}: cached - loading instead of recomputing")

    hand = [n for n in todo if n in HANDCRAFTED]
    if hand:
        print(f"Extracting handcrafted features: {', '.join(hand)}")
        for name, arr in extract_handcrafted(meta, hand).items():
            save_feature(name, arr, manifest, fp)
            print(f"  saved {name}: {arr.shape}")

    if "clip" in todo:
        print("Extracting CLIP embeddings")
        arr = extract_clip(meta, args.device, args.batch_size, args.clip_pretrained)
        save_feature("clip", arr, manifest, fp, {"model": f"{CLIP_MODEL}/{args.clip_pretrained}"})
        print(f"  saved clip: {arr.shape}")

    if not args.no_check:
        quality_check(meta, wanted)
    print("\nAll features ready in cache/features/")


if __name__ == "__main__":
    main()
