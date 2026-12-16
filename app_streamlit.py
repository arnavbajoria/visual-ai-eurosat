"""
app_streamlit.py  -  Streamlit front end for the EuroSAT visual explorer.

Run from the project folder (virtual environment active):   streamlit run app_streamlit.py
then open http://localhost:8501 . Local only (see .streamlit/config.toml; no usage statistics).

Thin front end: every grid, check and neighbour list comes from visual_ai_core.py (shared with
native_python.py and app_gradio.py). Sidebar controls like Coding Demo 05.
Streamlit reruns this whole script after every click, so:
  - grids are cached by their options with st.cache_data (same options again = instant);
  - the CLIP model, features and neighbour tables are loaded once per server process
    (they are cached inside grid_generator / visual_ai_core, which Python imports only once).
st.image cannot report clicks (Streamlit 1.68), so the grid is drawn inside an Altair chart with an
invisible rectangle over every tile; clicking a rectangle selects that tile.
Every control has a key ("c_" + its name in findings_tour.DEFAULTS), so a tour button can set it.
"""

import base64
import io

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import visual_ai_core as core
from config import CLASSES
from findings_tour import DEFAULTS, FINDINGS, STOPS, controls_for

st.set_page_config(page_title="EuroSAT Visual Explorer", layout="wide")


# ---------------------------------------------------------------- cached work

@st.cache_data(max_entries=100, show_spinner="Building the grid ...")
def cached_grid(n, subset, classes, seed, ordering, scan, feature, w, query, text, layout_method,
                rows, cols, tile):
    """make_grid, cached by its options. Returns plain values (the picture is redrawn when needed)."""
    r = core.make_grid(n=n, subset=subset, classes=list(classes) or None, seed=seed, ordering=ordering,
                       feature=feature, w=w, query=query, text=text, layout_method=layout_method,
                       scan=scan, rows=rows, cols=cols, tile=tile)
    return r.grid, r.summary, r.notes, r.classes_line, r.seconds


def clickable_grid(image, grid, tile, gap):
    """The grid picture inside an Altair chart, with one invisible, clickable rectangle per tile."""
    width, height = image.size
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    meta = core.gg._meta()
    step = tile + gap
    cells = pd.DataFrame([{"index": int(t), "id": meta.loc[t, "id"], "class": meta.loc[t, "class"],
                           "x0": c * step, "x1": c * step + tile, "y0": r * step, "y1": r * step + tile}
                          for (r, c), t in np.ndenumerate(grid) if t >= 0])
    # nice=False: by default Altair rounds an axis out (0..659 -> 0..700), which would shrink the
    # clickable boxes relative to the picture; zero=False and padding=0 keep the mapping exact.
    xs = alt.Scale(domain=[0, width], nice=False, zero=False, padding=0)
    ys = alt.Scale(domain=[0, height], nice=False, zero=False, padding=0, reverse=True)   # y = 0 at the top
    picture = alt.Chart(pd.DataFrame({"x": [0], "y": [0], "url": [url]})).mark_image(
        width=width, height=height, align="left", baseline="top").encode(
        x=alt.X("x:Q", scale=xs, axis=None), y=alt.Y("y:Q", scale=ys, axis=None), url="url:N")
    pick = alt.selection_point(name="pick", fields=["index"], on="click")
    boxes = alt.Chart(cells).mark_rect(fill="white", opacity=0.01).encode(
        x=alt.X("x0:Q", scale=xs, axis=None), x2="x1", y=alt.Y("y0:Q", scale=ys, axis=None), y2="y1",
        tooltip=["id", "class"]).add_params(pick)
    # autosize "none" + padding 0: the chart is exactly the picture's size, nothing is squeezed
    return (alt.layer(picture, boxes)
            .properties(width=width, height=height, autosize=alt.AutoSizeParams(type="none"), padding=0)
            .configure_view(strokeWidth=0))


def use_typed_id():
    """Callback when a tile id is typed: choose that tile (or remember the error to show)."""
    st.session_state["typed_error"] = None
    value = st.session_state["typed"].strip()
    if value:
        try:
            st.session_state["chosen"] = core.resolve_tile(value)
        except core.GridOptionError as e:
            st.session_state["typed_error"] = str(e)


def go_to_stop(number):
    st.session_state["stop"] = number


def open_preset(stop):
    """Callback of a tour button: set every control, choose the tile and switch to the Grid tab."""
    for name, value in controls_for(stop).items():
        st.session_state["c_" + name] = value
    chosen = st.session_state["c_chosen"]
    st.session_state["chosen"] = core.resolve_tile(chosen) if chosen else None
    st.session_state["typed_error"] = None
    st.session_state["tab"] = "Grid"


for name, value in DEFAULTS.items():                       # starting values, only if not set yet
    st.session_state.setdefault("c_" + name, value)
if st.session_state["c_colours"] not in core.COLOUR_CHOICES:
    st.session_state["c_colours"] = "rgb"                  # a preset asked for false colour, but it is not here

# ---------------------------------------------------------------- sidebar controls

st.html("<style>.block-container {padding: 3rem 2.5rem}</style>")     # less empty space around the page
st.title("EuroSAT Visual Explorer")
st.markdown(core.INTRO)

with st.sidebar:
    ordering = st.selectbox("Order: which tile comes first", list(core.ORDERING_LABELS), key="c_ordering",
                            format_func=core.ORDERING_LABELS.get)
    st.caption(core.ORDERING_HELP[ordering])
    scan = st.selectbox("Scan: how the order fills the grid", list(core.SCAN_LABELS), key="c_scan",
                        format_func=core.SCAN_LABELS.get)
    feature = st.selectbox("Compare tiles by", core.FEATURE_CHOICES, key="c_feature",
                           format_func=core.FEATURE_LABELS.get, help="used by the first two orders")
    w = None
    if feature == "hybrid":
        w = st.slider("Hybrid weight (1 = colour only, 0 = CLIP only)", 0.0, 1.0, step=0.05, key="c_w")
    query = st.text_input("Query tile (id or index)", key="c_query")
    text = st.text_input("Text to match", key="c_text", placeholder="e.g. a river",
                         help='sent to CLIP as "a satellite photo of ..."')
    colours = "rgb"
    if core.HAS_FALSE_COLOUR:
        colours = st.radio("Show tiles in", core.COLOUR_CHOICES, horizontal=True, key="c_colours",
                           format_func=core.COLOUR_LABELS.get, help=core.COLOUR_HELP)
    if not core.MS_COMPLETE:
        st.caption(core.MS_NOTE)
    with st.expander("Which tiles"):
        subset = st.radio("Take", core.SUBSETS, key="c_subset", format_func=core.SUBSET_LABELS.get)
        n = st.number_input("Number of tiles", 1, 27000, key="c_n")
        classes = st.multiselect("Only these classes (none = all)", CLASSES, key="c_classes")
        seed = st.number_input("Seed", 0, 10_000, key="c_seed")
    with st.expander("Grid size"):
        rows = st.number_input("Rows (0 = auto)", 0, 200, key="c_rows")
        cols = st.number_input("Columns (0 = auto)", 0, 200, key="c_cols")
        tile = st.select_slider("Tile size (px)", [16, 24, 32, 40, 48, 56, 64], key="c_tile")
        layout_method = st.radio("Map for the 2D map order", core.LAYOUT_METHODS, horizontal=True,
                                 key="c_layout_method", format_func=str.upper)

tab_tour, tab_grid, tab_maps = st.tabs(["Findings tour", "Grid", "Maps"], key="tab", on_change="rerun")

# ---------------------------------------------------------------- findings tour
with tab_tour:
    number = st.session_state.setdefault("stop", 0)
    stop = STOPS[number]
    words, picture = st.columns([1, 2], gap="large")
    with words:
        st.caption(f"Stop {number + 1} of {len(STOPS)}")
        st.subheader(stop["title"], anchor=False)
        st.markdown(stop["finding"])
        st.markdown(f"**What to look for.** {stop['look']}")
        back, forward = st.columns(2)
        back.button("Back", key="tour_back", disabled=number == 0, on_click=go_to_stop, args=(number - 1,),
                    width="stretch")
        forward.button("Next", key="tour_next", type="primary", disabled=number == len(STOPS) - 1,
                       on_click=go_to_stop, args=(number + 1,), width="stretch")
        if stop["preset"]:
            st.button(stop["button"], key="tour_open", on_click=open_preset, args=(stop,), width="stretch")
    picture.image(str(FINDINGS / stop["picture"]), width="stretch")
    with st.expander("All findings, with methods and limitations"):
        st.markdown(core.findings_text())

# ---------------------------------------------------------------- maps (before the grid: a bad grid option stops the script)
with tab_maps:
    st.markdown("CLIP's description of every tile, squeezed into two dimensions. Each panel highlights one class. "
                "**Maps suggest structure; they do not prove it** (Lecture 6).")
    for method, path in core.map_figures().items():
        st.image(str(path), caption=method.upper(), width="stretch")

# ---------------------------------------------------------------- grid + chosen tile
with tab_grid:
    try:
        grid, summary, notes, classes_line, seconds = cached_grid(
            int(n), subset, tuple(classes), int(seed), ordering, scan, feature, w, query or None,
            text or None, layout_method, int(rows) or None, int(cols) or None, int(tile))
    except core.GridOptionError as e:
        st.error(str(e))
        st.stop()

    # Streamlit lets a wide chart run underneath the next column, which would then catch the clicks.
    # So: the grid's column is at least as wide as the grid (or scrolls sideways if the page is
    # narrower), and the tile panel moves below it when both do not fit.
    grid_width = grid.shape[1] * (int(tile) + 1)
    chart_column = '[data-testid="stColumn"]:has([data-testid="stVegaLiteChart"])'
    st.html(f"""<style>
        [data-testid="stHorizontalBlock"]:has(> {chart_column}) {{flex-wrap: wrap}}
        {chart_column} {{min-width: min(100%, {grid_width}px); overflow: auto hidden}}
        {chart_column} + [data-testid="stColumn"] {{min-width: 320px}}
    </style>""")
    left, right = st.columns([3, 2], gap="medium")
    with right:
        st.subheader("Chosen tile")
        st.text_input("Click a tile in the grid, or type its id", key="typed", placeholder="ES11865",
                      on_change=use_typed_id)
        if st.session_state.get("typed_error"):
            st.error(st.session_state["typed_error"])
        nb_feature = st.selectbox("Find neighbours by", core.FEATURE_CHOICES, key="c_nb_feature",
                                  format_func=core.FEATURE_LABELS.get)
        far = core.HAS_LOCATIONS and st.checkbox(
            f"Ignore tiles within {core.FAR_KM} km", key="c_far",
            help="nearby tiles may share the same satellite image, light and season")
        nb_w = w if w is not None else 0.5

    # which tile is chosen: whichever happened last, a NEW click or a typed id (see use_typed_id)
    picked = st.session_state.get("grid", {}).get("selection", {}).get("pick", [])
    pick = int(picked[0]["index"]) if picked else None
    if pick is not None and pick != st.session_state.get("last_pick"):
        st.session_state["chosen"] = pick
    st.session_state["last_pick"] = pick
    chosen = st.session_state.get("chosen")
    nbs = core.neighbours(chosen, nb_feature, nb_w, far=far) if chosen is not None else []

    with left:
        image = core.draw(grid, int(tile), 1, chosen=chosen, neighbour_tiles=[nb["index"] for nb in nbs],
                          colours=colours)
        st.altair_chart(clickable_grid(image, grid, int(tile), 1), on_select="rerun", selection_mode="pick",
                        key="grid", width="content", theme=None)   # theme=None: no Streamlit restyling
        st.caption(f"**{summary}** ({seconds:.2f} s)")
        for note in notes:
            st.caption(f"note: {note}")
        if classes_line:
            st.caption(classes_line)
        st.caption("**Orange** outline: the chosen tile. **Blue**: its neighbours, if they are in the grid. "
                   "Hover over a tile for its id and class.")

    with right:
        if chosen is None:
            st.info("Click a tile in the grid to see what it resembles.")
        else:
            d = core.tile_details(chosen)
            a, b = st.columns([1, 1])
            a.image(core.tile_picture(chosen, colours=colours), caption=f"{d['id']} ({d['class']})", width=192)
            b.markdown("\n".join(f"- **{k}**: {v}" for k, v in d.items() if k not in ("id", "class")))
            same = sum(nb["same_class"] for nb in nbs)
            st.markdown(f"**{same} of {len(nbs)}** nearest neighbours ({nb_feature}"
                        f"{f', none within {core.FAR_KM} km' if far else ''}) are also {d['class']}.")
            if nb_feature == "hybrid":
                st.caption(f"Hybrid scores (w = {nb_w:.2f}) are z-scores: how many standard deviations a tile "
                           "is above the average tile, so they can exceed 1.")
            for start in (0, 5):
                for col, nb in zip(st.columns(5), nbs[start:start + 5]):
                    col.image(core.tile_picture(nb["index"], 96, colours),
                              caption=core.neighbour_caption(nb), width="stretch")
            with st.expander("Similarity and distance of each neighbour"):
                st.markdown(core.neighbour_table(nbs))
                st.caption(core.SCORE_NOTE)
