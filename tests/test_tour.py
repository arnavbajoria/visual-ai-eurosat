"""
tests/test_tour.py  -  checks the findings tour and its buttons in both apps.
Run from the project folder:   python tests/test_tour.py
"""

import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import findings_tour as tour
import visual_ai_core as core


def test_every_number_in_the_tour_is_in_the_approved_findings():
    approved = core.findings_text()
    for stop in tour.STOPS:
        words = stop["finding"] + " " + stop["look"]
        for number in re.findall(r"\d+\.\d+|ES\d{5}", words):
            assert number in approved, (stop["title"], number)
    assert len(tour.STOPS) == 8 and all((tour.FINDINGS / s["picture"]).exists() for s in tour.STOPS)


def test_presets_build_and_name_real_controls():
    for stop in tour.STOPS:
        if stop["preset"] is None:
            assert stop["button"] is None
            continue
        assert set(stop["preset"]) <= set(tour.DEFAULTS), stop["title"]
        c = tour.controls_for(stop)
        r = core.make_grid(n=c["n"], subset=c["subset"], classes=c["classes"] or None, ordering=c["ordering"],
                           scan=c["scan"], feature=c["feature"], query=c["query"], text=c["text"], colours=c["colours"])
        assert (r.grid >= 0).sum() == c["n"], stop["title"]
        if c["chosen"]:
            assert core.resolve_tile(c["chosen"]) in r.grid, stop["title"]


def test_gradio_tour():
    import app_gradio as app
    assert set(app.CONTROL_NAMES) == set(tour.DEFAULTS)
    for k, stop in enumerate(tour.STOPS):
        number, words, picture, back, forward, button = app.show_stop(k)
        assert number == k and stop["title"] in words and Path(picture).exists()
        assert back.interactive == (k > 0) and forward.interactive == (k < 7)
        assert button.visible == (stop["preset"] is not None)
        if stop["preset"]:
            values = dict(zip(app.CONTROL_NAMES, app.preset_values(k)))
            assert all(values[name] == v for name, v in stop["preset"].items())
    keep = core.COLOUR_CHOICES
    core.COLOUR_CHOICES = ["rgb"]                                  # as if the 13-band data were missing
    try:
        assert dict(zip(app.CONTROL_NAMES, app.preset_values(2)))["colours"] == "rgb"
    finally:
        core.COLOUR_CHOICES = keep


def test_streamlit_tour():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app_streamlit.py"), default_timeout=120).run()
    assert at.subheader[0].value == tour.STOPS[0]["title"] and at.button(key="tour_back").disabled
    at.button(key="tour_next").click().run()
    at.button(key="tour_next").click().run()
    assert at.subheader[0].value == tour.STOPS[2]["title"]
    at.button(key="tour_open").click().run()                       # forest and lake in false colour
    assert not at.exception, at.exception
    state = at.session_state
    assert state["c_classes"] == ["Forest", "SeaLake"] and state["c_colours"] == "false" and state["tab"] == "Grid"
    assert state["chosen"] == core.resolve_tile("ES24712")
    assert any("196 tiles" in c.value for c in at.caption)
    for _ in range(5):
        at.button(key="tour_next").click().run()
    assert at.subheader[0].value == tour.STOPS[7]["title"] and at.button(key="tour_next").disabled
    at.sidebar.selectbox[0].set_value("text").run()                # a bad grid option must not blank the other tabs
    assert at.error and at.subheader[0].value == tour.STOPS[7]["title"] and not at.exception


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for t in tests:
        start = time.time()
        t()
        print(f"PASS  {t.__name__}  ({time.time() - start:.1f} s)")
    print(f"All {len(tests)} tests passed.")
