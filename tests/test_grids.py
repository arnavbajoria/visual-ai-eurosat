"""
tests/test_grids.py  -  checks that grid_generator.py does what it claims.

Needs the cached features, thumbnails and CLIP map (run extract_features.py and visual_analysis.py first).
Run from the project folder:   python tests/test_grids.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the project folder

import numpy as np

import grid_generator as gg
from config import FEATURE_DIR

SIZES = [(1, 1), (1, 7), (7, 1), (2, 2), (3, 3), (4, 4), (5, 8), (8, 5), (20, 20), (13, 37)]


def adjacent(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def jumps(cells):
    return sum(not adjacent(a, b) for a, b in zip(cells, cells[1:]))


def test_every_scan_visits_every_cell_once():
    for name, scan in gg.SCANS.items():
        for rows, cols in SIZES:
            cells = scan(rows, cols)
            assert len(cells) == rows * cols, f"{name} {rows}x{cols}: {len(cells)} cells"
            assert sorted(cells) == [(r, c) for r in range(rows) for c in range(cols)], \
                f"{name} {rows}x{cols}: misses or repeats a cell"


def test_spiral_starts_near_centre_and_moves_cell_by_cell():
    """Every step is to an adjacent cell on ANY shape. The first cell is within one cell of the
    centre on square and near-square grids (|rows - cols| <= 1); on longer rectangles the spiral
    starts at one end of the middle segment, so we only report that distance."""
    offsets = {}
    shapes = SIZES + [(r, c) for r in range(1, 13) for c in range(1, 13)]
    for rows, cols in shapes:
        cells = gg.scan_spiral(rows, cols)
        assert jumps(cells) == 0, f"spiral {rows}x{cols} jumps"
        r0, c0 = cells[0]
        off = max(abs(r0 - (rows - 1) / 2), abs(c0 - (cols - 1) / 2))
        if abs(rows - cols) <= 1:
            assert off <= 1, f"spiral {rows}x{cols} starts {off} cells from the centre"
        else:
            offsets[f"{rows}x{cols}"] = off
    assert gg.scan_spiral(5, 5)[0] == (2, 2)                        # exact centre of an odd square
    worst = sorted(offsets.items(), key=lambda kv: -kv[1])[:4]
    print(f"      (rectangles, start distance from centre, largest: {dict(worst)}; "
          f"20x30: {max(abs(a - b) for a, b in zip(gg.scan_spiral(20, 30)[0], (9.5, 14.5)))})")


def test_zigzag_steps_are_neighbours():
    for rows, cols in SIZES:
        assert jumps(gg.scan_zigzag(rows, cols)) == 0


def test_hilbert_adjacent_on_power_of_two_squares():
    """Consecutive Hilbert cells are adjacent on power-of-two squares. After clipping to other
    sizes the curve can jump; we only count those jumps (printed), we do not claim adjacency."""
    for n in [1, 2, 4, 8, 16, 32, 64]:
        cells = gg.scan_hilbert(n, n)
        assert jumps(cells) == 0, f"hilbert {n}x{n} has a jump"
        assert cells[0] == (0, 0)
    report = {f"{r}x{c}": jumps(gg.scan_hilbert(r, c)) for r, c in [(20, 20), (5, 8), (13, 37), (30, 40)]}
    print(f"      (clipped Hilbert, number of jumps: {report})")


def test_orderings_are_valid_permutations():
    subset = gg.select_subset(300, "stratified", seed=3)
    query = int(subset[17])
    orders = {
        "original": gg.order_original(subset),
        "random": gg.order_random(subset, seed=1),
        "query clip": gg.order_by_query(subset, query, "clip"),
        "query avg_rgb": gg.order_by_query(subset, query, "avg_rgb"),
        "query hybrid": gg.order_by_query(subset, query, "hybrid", w=0.3),
        "walk clip": gg.order_greedy_walk(subset, query, "clip"),
        "walk hybrid": gg.order_greedy_walk(subset, query, "hybrid", w=0.7),
        "text": gg.order_by_text(subset, "a river"),
    }
    for name, order in orders.items():
        assert len(order) == len(subset), name
        assert np.array_equal(np.sort(order), np.sort(subset)), f"{name}: not a permutation of the subset"
    for name in ["query clip", "query avg_rgb", "query hybrid", "walk clip", "walk hybrid"]:
        assert orders[name][0] == query, f"{name}: does not start at the query tile"
    assert not np.array_equal(orders["random"], gg.order_random(subset, seed=2)), "seed has no effect"
    assert np.array_equal(orders["random"], gg.order_random(subset, seed=1)), "same seed must repeat"


def test_query_order_is_by_decreasing_similarity():
    subset = gg.select_subset(200, "random", seed=5)
    query = int(subset[0])
    order = gg.order_by_query(subset, query, "clip")
    s = gg.similarity([query], order[1:], "clip")[0]
    assert np.all(np.diff(s) <= 1e-12)


def test_greedy_walk_takes_most_similar_unused_tile():
    subset = gg.select_subset(150, "random", seed=4)
    order = gg.order_greedy_walk(subset, int(subset[10]), "clip")
    s = gg.similarity(order, order, "clip")
    for k in range(len(order) - 1):                  # step k -> k+1 must be the best among the rest
        assert s[k, k + 1] >= s[k, k + 1:].max() - 1e-12, f"step {k} is not the most similar unused tile"


def test_hybrid_is_fair_and_has_the_right_endpoints():
    a = gg.select_subset(120, "random", seed=6)
    hist, clip = gg.similarity(a, a, gg.HYBRID_HIST), gg.similarity(a, a, "clip")
    off = a[:, None] != a[None, :]
    print(f"      (raw spread before z-scoring: CLIP sd {clip[off].std():.3f}, colour sd {hist[off].std():.3f})")
    for s in (gg.zscore(hist, a, a), gg.zscore(clip, a, a)):             # equal footing after z-scoring
        assert abs(s[off].mean()) < 1e-9 and abs(s[off].std() - 1) < 1e-9
    assert np.allclose(gg.similarity(a, a, "hybrid", w=1.0), gg.zscore(hist, a, a))
    assert np.allclose(gg.similarity(a, a, "hybrid", w=0.0), gg.zscore(clip, a, a))
    # z-scoring keeps the order: hybrid at w = 1 / 0 ranks tiles exactly like colour / CLIP alone
    q = int(a[5])
    assert np.array_equal(gg.order_by_query(a, q, "hybrid", w=1.0), gg.order_by_query(a, q, gg.HYBRID_HIST))
    assert np.array_equal(gg.order_by_query(a, q, "hybrid", w=0.0), gg.order_by_query(a, q, "clip"))
    assert np.array_equal(gg.order_greedy_walk(a, q, "hybrid", w=0.0), gg.order_greedy_walk(a, q, "clip"))
    try:
        gg.similarity(a, a, "hybrid", w=1.5)
        raise AssertionError("w outside 0..1 should be refused")
    except ValueError:
        pass


def test_walk_size_limit():
    try:
        gg.order_greedy_walk(gg.select_subset(gg.MAX_WALK_TILES + 1, "random"))
        raise AssertionError("walk over MAX_WALK_TILES should be refused")
    except ValueError:
        pass


def test_text_query_uses_template_and_real_clip():
    """The text is wrapped as 'a satellite photo of ...', and real CLIP (not a stand-in) ranks the tiles."""
    subset = gg.select_subset(300, "stratified", seed=9)
    order = gg.order_by_text(subset, "a river")
    e = gg.text_embedding("a satellite photo of a river")
    assert abs(np.linalg.norm(e) - 1) < 1e-6 and e.shape == (512,)
    s = gg._features("clip")[subset].astype(np.float64) @ e
    assert np.array_equal(order, subset[np.argsort(-s, kind="stable")]), "template not applied"
    assert s.std() > 0.005, "all tiles score the same: text embedding looks broken"
    model, _, _, device = gg._clip_model()
    print(f"      (CLIP text model on {device}; score range {s.min():.3f}..{s.max():.3f})")


def test_arrange_puts_kth_tile_in_kth_cell():
    order = np.arange(100, 110)
    for name, scan in gg.SCANS.items():
        grid = gg.arrange(order, 3, 4, name)
        for k, (r, c) in enumerate(scan(3, 4)):
            assert grid[r, c] == (order[k] if k < len(order) else -1), name
    try:
        gg.arrange(np.arange(13), 3, 4)
        raise AssertionError("too many tiles should be refused")
    except ValueError:
        pass


def test_layout_grid():
    subset = gg.select_subset(390, "stratified", seed=8)
    grid = gg.layout_grid(subset, 20, 20, "umap")
    placed = grid[grid >= 0]
    assert np.array_equal(np.sort(placed), np.sort(subset)), "every tile exactly once"
    assert (grid < 0).sum() == 400 - 390, "the rest of the cells stay empty"
    # the optimal assignment must cost no more than a random one (same cost definition)
    from visual_analysis import get_map
    xy = get_map("umap")[0][subset].astype(np.float64)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    xy[:, 1] = 1 - xy[:, 1]
    centre = lambda r, c: np.array([(c + 0.5) / 20, (r + 0.5) / 20])
    pos = {int(t): centre(r, c) for (r, c), t in np.ndenumerate(grid) if t >= 0}
    cost = sum(((xy[i] - pos[int(t)]) ** 2).sum() for i, t in enumerate(subset))
    rng = np.random.default_rng(0)
    cells = [(r, c) for r in range(20) for c in range(20)]
    rand = rng.permutation(len(cells))[:len(subset)]
    rand_cost = sum(((xy[i] - centre(*cells[j])) ** 2).sum() for i, j in enumerate(rand))
    assert cost < rand_cost, (cost, rand_cost)
    print(f"      (layout cost {cost:.2f} vs random placement {rand_cost:.2f})")
    try:
        gg.layout_grid(gg.select_subset(2600, "random"), 60, 60)
        raise AssertionError("more than MAX_LAYOUT_TILES should be refused")
    except ValueError:
        pass


def test_select_subset():
    s = gg.select_subset(400, "stratified", seed=0)
    classes = gg._meta()["class_idx"].to_numpy()[s]
    assert len(s) == 400 and len(np.unique(s)) == 400
    assert np.all(np.bincount(classes, minlength=10) == 40), "stratified: 40 per class"
    assert np.array_equal(s, gg.select_subset(400, "stratified", seed=0)), "seeded subset must repeat"
    assert np.all(np.diff(s) > 0), "returned sorted"
    only = gg.select_subset(100, "random", seed=1, classes=["River", "Highway"])
    assert set(gg._meta()["class"].to_numpy()[only]) <= {"River", "Highway"}
    assert np.array_equal(gg.select_subset(5, "first"), np.arange(5))


def test_render_grid_size_and_empty_cells():
    grid = np.array([[0, 1, -1], [2, -1, 3]])
    img = gg.render_grid(grid, tile=32, gap=1)
    assert img.size == (3 * 33 - 1, 2 * 33 - 1)
    assert img.getpixel((2 * 33 + 5, 5)) == (255, 255, 255), "empty cell should stay background"
    assert gg.render_grid(grid, tile=64, gap=0).size == (192, 128)


def test_top_n_over_all_tiles_matches_brute_force():
    """select_top ranks the WHOLE dataset (or the chosen classes). Checked against numpy written
    out by hand: text (CLIP), a cosine feature, avg_rgb (euclidean) and the z-scored hybrid."""
    meta = gg._meta()
    n_all = len(meta)
    clip = np.load(FEATURE_DIR / "clip.npy").astype(np.float64)
    q = int(meta.index[meta["id"] == "ES21560"][0])

    # text: CLIP dot product with the wrapped text, best 50 of all 27,000
    t = gg.text_embedding(gg.TEXT_TEMPLATE.format("a forest"))
    order, scores = gg.select_top(50, text="a forest")
    expected = np.argsort(-(clip @ t), kind="stable")[:50]
    assert np.array_equal(order, expected), "text top-50 differs from brute force"
    assert np.all(np.diff(scores) <= 0), "scores are not best-first"

    # avg_rgb: smallest straight-line distance first; the query itself comes first
    rgb = np.load(FEATURE_DIR / "avg_rgb.npy").astype(np.float64)
    d = np.linalg.norm(rgb - rgb[q], axis=1)
    d[q] = -1
    order, _ = gg.select_top(40, query=q, feature="avg_rgb")
    assert order[0] == q and np.array_equal(np.sort(order), np.sort(np.argsort(d, kind="stable")[:40]))

    # ties: with hist_joint many tiles share the exact same vector; the query must still come first
    hj = np.load(FEATURE_DIR / "hist_joint.npy")
    _, first, group = np.unique(hj, axis=0, return_index=True, return_inverse=True)
    tied = int(np.flatnonzero(first[group.ravel()] < np.arange(n_all))[0])    # has an identical EARLIER tile
    assert gg.select_top(5, query=tied, feature="hist_joint")[0][0] == tied, "query tile not first on a tie"

    # hybrid restricted to two classes: z-score each cosine over the pool (self excluded), then mix
    classes = ["River", "Highway"]
    pool = np.flatnonzero(meta["class"].isin(classes).to_numpy())
    hist = np.load(FEATURE_DIR / f"{gg.HYBRID_HIST}.npy").astype(np.float64)
    def z(v):
        keep = pool != q
        return (v - v[keep].mean()) / v[keep].std()
    mix = 0.3 * z(hist[pool] @ hist[q]) + 0.7 * z(clip[pool] @ clip[q])
    mix[pool == q] = np.inf
    order, _ = gg.select_top(60, query=q, feature="hybrid", w=0.3, classes=classes)
    assert np.array_equal(order, pool[np.argsort(-mix, kind="stable")[:60]]), "hybrid top-60 differs"
    assert set(meta.loc[order, "class"]) <= set(classes), "tiles from other classes got in"

    # build_top_grid keeps the rank order along the scan; bad input is refused
    grid, order, _ = gg.build_top_grid(4, 5, "spiral", text="a forest")
    assert [grid[r, c] for r, c in gg.scan_spiral(4, 5)] == list(order) and len(order) == 20
    for bad in (dict(n=0, text="x"), dict(n=n_all + 1, text="x"), dict(n=5),
                dict(n=5, text="x", query=q), dict(n=3001, text="x", classes=["SeaLake"])):
        try:
            gg.select_top(**bad)
        except ValueError:
            continue
        raise AssertionError(f"select_top accepted {bad}")


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for t in tests:
        start = time.time()
        t()
        print(f"PASS  {t.__name__}  ({time.time() - start:.1f} s)")
    print(f"All {len(tests)} tests passed.")
