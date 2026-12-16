"""
tests/test_core_extras.py  -  NDVI, 13-band, false colour and the 100 km switch in the shared core and
both apps, and the same project WITHOUT the optional 13-band data.

Needs the 13-band caches (multispectral.py). Run:   python tests/test_core_extras.py
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import numpy as np

import geography as geo
import grid_generator as gg
import visual_ai_core as core


def test_euclidean_similarity_by_hand_and_in_little_memory():
    rows = gg.select_subset(40)
    f = gg._features("ms_stats").astype(float)
    by_hand = [[-np.sqrt(((f[a] - f[b]) ** 2).sum()) for b in rows] for a in rows]
    assert np.allclose(gg.similarity(rows, rows, "ms_stats"), by_hand)
    many = gg.select_subset(2500)
    tracemalloc.start()
    gg.similarity(many, many, "ms_stats")
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    assert peak < 80, f"{peak:.0f} MB"


def test_false_colour_changes_the_pictures_not_the_arrangement():
    options = dict(ordering="query", query="ES21560", scan="spiral", n=100)
    a, b = core.make_grid(**options), core.make_grid(**options, colours="false")
    assert np.array_equal(a.grid, b.grid) and a.image.size == b.image.size
    assert a.image.tobytes() != b.image.tobytes()
    forest = np.asarray(core.tile_picture(5000, 64, "false"), float).mean(axis=(0, 1))     # ES05001, Forest
    lake = np.asarray(core.tile_picture(24711, 64, "false"), float).mean(axis=(0, 1))      # ES24712, SeaLake
    assert forest[0] > 2 * forest[2] and lake[0] < forest[0] / 2           # plants red, water dark
    small = np.asarray(gg.tile_image(5000, 32, "false"), float).mean(axis=(0, 1))
    assert np.abs(small - forest).max() < 3                                # thumbnail and 64 px agree


def test_100_km_switch_agrees_with_geography():
    labels = gg._meta()["class_idx"].to_numpy()
    for name in ["clip", "hist_concat", "ms_stats"]:
        far = geo.get_far_neighbours(name)[core.FAR_KM]
        for i in range(0, 27000, 2700):
            nbs = core.neighbours(i, name, far=True)
            assert min(nb["km"] for nb in nbs) >= core.FAR_KM
            assert len({nb["index"] for nb in nbs} & set(far[i])) >= 9, (name, i)          # ties may differ
            assert all(nb["same_class"] == (labels[nb["index"]] == labels[i]) for nb in nbs)
    assert min(nb["km"] for nb in core.neighbours(5000, "ms_stats")) < core.FAR_KM


def test_a_real_gradio_click_delivers_the_options_in_order():
    """Gradio itself puts the click (gr.SelectData) into the arguments; check colours and far survive."""
    import gradio as gr
    from gradio.helpers import special_args
    import app_gradio as app
    _, _, state = app.build(400, "stratified", [], 0, "query", "spiral", "clip", 0.5, "ES21560", "",
                            "umap", None, None, 32)
    click = gr.EventData(None, {"index": [5, 5], "value": None})
    args, *_ = special_args(app.on_grid_click, [state, "clip", 0.5, "false", True], None, click)
    assert isinstance(args[3], gr.SelectData) and args[4:] == ["false", True]
    out = app.on_grid_click(*args)
    assert out[4] == state["grid"][0, 0] and "none within 100 km" in out[2]


def test_table_without_locations():
    nb = {"rank": 1, "id": "ES00001", "class": "River", "same_class": False, "similarity": 0.5, "km": None}
    assert "| ? |" in core.neighbour_table([nb]) and "✗" in core.neighbour_table([nb])


def test_both_apps_offer_the_extras():
    import app_gradio as app
    _, _, state = app.build(400, "stratified", [], 0, "query", "spiral", "ms_stats", 0.5, "ES21560", "",
                            "umap", None, None, 32, "false")
    before = state["grid"].copy()
    plain = app.on_panel_option(state, None, "clip", 0.5, "rgb", False)[0]
    false = app.on_panel_option(state, None, "clip", 0.5, "false", False)[0]
    assert plain.tobytes() != false.tobytes() and np.array_equal(state["grid"], before)
    assert "none within 100 km" in app.on_tile_id(state, "ES05001", "ndvi_hist", 0.5, "false", True)[2]

    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app_streamlit.py"), default_timeout=120).run()
    at.sidebar.radio[0].set_value("false").run()
    at.sidebar.selectbox[2].set_value("ndvi_hist").run()
    at.text_input(key="typed").input("ES05001").run()
    at.checkbox[0].check().run()
    assert not at.exception, at.exception
    assert any("none within 100 km" in m.value for m in at.markdown)


WITHOUT = '''
import os, subprocess, sys
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import visual_ai_core as core
assert core.PROJECT != core.Path(sys.argv[1]), "this must run on the copy"
assert core.EXTRA_FEATURES == [] and core.COLOUR_CHOICES == ["rgb"] and not core.MS_COMPLETE
assert "ms_stats" not in core.FEATURE_CHOICES and len(core.FEATURE_CHOICES) == 8
for options in [dict(feature="ms_stats", ordering="walk"), dict(colours="false")]:
    try:
        core.make_grid(**options)
        raise SystemExit("accepted without the data")
    except core.GridOptionError as e:
        assert "multispectral.py" in str(e) and "\\n" not in str(e)
assert core.neighbours(5000, "clip", far=True)[0]["km"] >= 100            # locations.csv is in Git
import app_gradio as app
img, info, state = app.build(400, "stratified", [], 0, "query", "spiral", "clip", 0.5, "ES21560", "", "umap", None, None, 32)
assert img.size == (659, 659) and len(app.on_tile_id(state, "ES11865", "clip", 0.5)[3]) == 10
assert not app.colours.visible
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app_streamlit.py", default_timeout=120).run()
assert not at.exception, at.exception
at.text_input(key="typed").input("ES11865").run()
assert not at.exception and any("also Industrial" in m.value for m in at.markdown)
assert any("multispectral.py" in c.value for c in at.sidebar.caption)
r = subprocess.run([sys.executable, "native_python.py", "--feature", "ndvi_hist", "--ordering", "walk"], capture_output=True, text=True)
assert r.returncode == 2 and "multispectral.py" in r.stderr, r
print("works without the 13-band data")
'''


def test_everything_works_without_the_13_band_data():
    """Run the real code in a copy of the project that has no 13-band files or caches."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "project"
        for sub in ["data", "cache/features", "cache/neighbours", "outputs/grids"]:
            (copy / sub).mkdir(parents=True)
        for path in [*ROOT.glob("*.py"), ROOT / "metadata.csv", ROOT / "locations.csv"]:
            shutil.copy(path, copy)
        for name in ["data/raw", "cache/thumbs_32.npy", "cache/maps", "findings", ".streamlit", "outputs/analysis"]:
            (copy / name).symlink_to(ROOT / name)
        for sub in ["cache/features", "cache/neighbours"]:
            for path in (ROOT / sub).iterdir():
                if path.suffix in (".npy", ".npz") and not path.name.startswith(("ndvi_hist", "ms_stats")):
                    (copy / sub / path.name).symlink_to(path)
            manifest = json.loads((ROOT / sub / "manifest.json").read_text())
            manifest = {k: v for k, v in manifest.items() if not k.startswith(("ndvi_hist", "ms_stats"))}
            (copy / sub / "manifest.json").write_text(json.dumps(manifest))
        r = subprocess.run([sys.executable, "-c", WITHOUT, str(ROOT)], cwd=copy, capture_output=True, text=True)
        assert r.returncode == 0 and "works without" in r.stdout, r.stdout[-1500:] + r.stderr[-3000:]


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for t in tests:
        start = time.time()
        t()
        print(f"PASS  {t.__name__}  ({time.time() - start:.1f} s)")
    print(f"All {len(tests)} tests passed.")
