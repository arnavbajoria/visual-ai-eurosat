"""
tests/test_apps.py  -  checks visual_ai_core.py and both apps (without opening a browser).

Run from the project folder:   python tests/test_apps.py
"""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import numpy as np

import grid_generator as gg
import visual_ai_core as core
from config import FEATURE_DIR
from visual_analysis import get_neighbours


def test_tile_at_maps_every_pixel_of_every_cell():
    """Every pixel inside a cell gives that cell's tile; gaps, empty cells and outside give None."""
    rng = np.random.default_rng(0)
    for rows, cols, tile, gap in [(3, 4, 32, 1), (5, 2, 16, 2), (1, 1, 64, 0), (2, 3, 8, 3)]:
        grid = rng.integers(0, 27000, size=(rows, cols))
        grid[-1, -1] = -1                                          # one empty cell
        step = tile + gap
        width, height = cols * step - gap, rows * step - gap        # size of render_grid's picture
        for y in range(height):
            for x in range(width):
                r, c = y // step, x // step
                inside = x % step < tile and y % step < tile and grid[r, c] >= 0
                expected = int(grid[r, c]) if inside else None
                assert core.tile_at(grid, x, y, tile, gap) == expected, (rows, cols, tile, gap, x, y)
        for x, y in [(-1, 0), (0, -1), (width, 0), (0, height), (10_000, 10_000)]:
            assert core.tile_at(grid, x, y, tile, gap) is None


def test_neighbours_cached_and_live_hybrid():
    """7 features: exactly the cached rows. Hybrid: brute force with numpy written out by hand."""
    meta = gg._meta()
    for feature in core.FEATURE_CHOICES[:-1]:
        idx, sim, _ = get_neighbours(feature)
        for i in (0, 11864, 26999):
            nbs = core.neighbours(i, feature)
            assert [nb["index"] for nb in nbs] == list(idx[i]), feature
            assert np.allclose([nb["similarity"] for nb in nbs], sim[i], atol=1e-4), feature
            assert all(nb["same_class"] == (meta.loc[nb["index"], "class"] == meta.loc[i, "class"]) for nb in nbs)
    clip = np.load(FEATURE_DIR / "clip.npy").astype(np.float64)
    hist = np.load(FEATURE_DIR / f"{gg.HYBRID_HIST}.npy").astype(np.float64)
    q, w = 11864, 0.3
    others = np.arange(len(meta)) != q
    def z(v):
        return (v - v[others].mean()) / v[others].std()
    mix = w * z(hist @ hist[q]) + (1 - w) * z(clip @ clip[q])
    mix[q] = -np.inf
    expected = list(np.argsort(-mix, kind="stable")[:10])
    assert [nb["index"] for nb in core.neighbours(q, "hybrid", w)] == expected
    assert q not in expected


def test_make_grid_refuses_bad_options_with_one_sentence():
    bad = [dict(ordering="query"), dict(ordering="text", text="  "), dict(n=0), dict(w=2, feature="hybrid"),
           dict(classes=["Rivers"]), dict(ordering="walk", query="ES21560", n=3000), dict(subset="top"),
           dict(ordering="query", query="ES99999"), dict(scan="spirl"), dict(tile=2), dict(rows=0),
           dict(n=400, rows=10, cols=10)]
    for options in bad:
        try:
            core.make_grid(**options)
        except core.GridOptionError as e:
            assert "\n" not in str(e) and len(str(e)) < 200, str(e)
            continue
        raise AssertionError(f"make_grid accepted {options}")


def test_gradio_handlers():
    import gradio as gr
    import app_gradio as app
    img, info, state = app.build(400, "stratified", [], 0, "query", "spiral", "clip", 0.5, "ES21560", "",
                                 "umap", None, None, 32)
    assert img.size == (659, 659) and "400 tiles" in info
    grid = state["grid"]
    for r, c in [(0, 0), (7, 12), (19, 19)]:
        evt = type("Evt", (), {"index": [c * 33 + 5, r * 33 + 30]})()
        out = app.on_grid_click(state, "clip", 0.5, evt)
        assert out[4] == grid[r, c], "the click chose the wrong tile"
        assert len(out[3]) == 10 and out[0].size == img.size
    out = app.on_tile_id(state, "es11865", "hybrid", 0.5)
    assert out[4] == 11864 and "z-scores" in out[2]


def test_gradio_gap_click_keeps_the_grid():
    """A click on a gap, an empty cell or outside the picture, a bad tile id and bad grid options
    must show a warning and leave EVERY output unchanged (gr.skip). Raising gr.Error instead
    puts all outputs, including the grid image, into an error state: the bug Arnav found 11 Dec."""
    import gradio as gr
    import app_gradio as app
    warnings = []
    real_warning, app.gr.Warning = app.gr.Warning, lambda message: warnings.append(message)
    try:
        img, info, state = app.build(400, "stratified", [], 0, "query", "spiral", "clip", 0.5, "ES21560",
                                     "", "umap", None, None, 32)
        grid_before = state["grid"].copy()
        skip = type(gr.skip())
        state["grid"][0, 1] = -1                                     # make one empty cell
        clicks = {"gap": [32, 5], "gap row": [5, 32], "empty cell": [33 + 5, 5], "outside": [5000, 5],
                  "no picture": None}
        for name, index in clicks.items():
            out = app.on_grid_click(state, "clip", 0.5, type("Evt", (), {"index": index})())
            assert len(out) == 5 and all(isinstance(o, skip) for o in out), f"{name}: an output was changed"
        out = app.on_tile_id(state, "banana", "clip", 0.5)
        assert all(isinstance(o, skip) for o in out), "bad tile id changed an output"
        out = app.build(400, "top", [], 0, "walk", "spiral", "clip", 0.5, "ES21560", "", "umap", None, None, 32)
        assert len(out) == 3 and all(isinstance(o, skip) for o in out), "bad options blanked the grid"
        assert len(warnings) == 7 and "gap" in warnings[0] and "query or text" in warnings[-1], warnings
        state["grid"][0, 1] = grid_before[0, 1]
        assert np.array_equal(state["grid"], grid_before), "the grid itself was modified"
    finally:
        app.gr.Warning = real_warning


def test_streamlit_app_runs_and_reacts():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app_streamlit.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert any("400 tiles" in m.value for m in at.markdown), "no grid summary"
    assert any("Click a tile" in i.value for i in at.info)

    at.text_input(key="typed").input("es11865").run()                 # choose a tile by typing
    assert not at.exception, at.exception
    assert any("nearest neighbours (clip) are also Industrial" in m.value for m in at.markdown)

    at.text_input(key="typed").input("banana").run()                  # a bad id: friendly error
    assert any("not a known tile id" in e.value for e in at.error)

    at.sidebar.selectbox[0].set_value("text").run()                   # text ordering without text
    assert any("needs some text" in e.value for e in at.error)
    at.sidebar.text_input[1].input("a forest").run()
    assert not at.exception and not any("needs some text" in e.value for e in at.error)

    at.sidebar.selectbox[2].set_value("hybrid").run()                 # the w slider appears for hybrid
    assert any("Hybrid weight" in s.label for s in at.sidebar.slider)


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for t in tests:
        start = time.time()
        t()
        print(f"PASS  {t.__name__}  ({time.time() - start:.1f} s)")
    print(f"All {len(tests)} tests passed.")
