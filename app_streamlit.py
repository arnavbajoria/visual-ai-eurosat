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
"""

import base64
import io

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import visual_ai_core as core
from config import CLASSES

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


# ---------------------------------------------------------------- sidebar controls

st.title("EuroSAT Visual Explorer")
st.caption("27,000 Sentinel-2 tiles (64×64 px, 10 land-use classes). **The ordering decides which tile is "
           "1st, 2nd, ...; the scan decides which cell is 1st, 2nd, ...** (Lecture 10). Click a tile to see "
           "its nearest neighbours.")

with st.sidebar:
    st.header("Grid")
    ordering = st.selectbox("Ordering", core.gg.ORDERINGS, index=core.gg.ORDERINGS.index("query"),
                            help="original | random | query (most similar to the query tile first) | walk "
                                 "(greedy nearest-neighbour walk from the query tile) | text (CLIP text "
                                 "query) | layout (UMAP/PCA map snapped to the grid)")
    scan = st.selectbox("Scan", list(core.gg.SCANS), index=list(core.gg.SCANS).index("spiral"),
                        help="raster | zigzag (snake) | spiral (from the centre) | hilbert")
    feature = st.selectbox("Feature (query and walk)", core.FEATURE_CHOICES, index=core.FEATURE_CHOICES.index("clip"))
    w = None
    if feature == "hybrid":
        w = st.slider("Hybrid weight w (1 = colour only, 0 = CLIP only)", 0.0, 1.0, 0.5, 0.05)
    colours = "rgb"
    if core.HAS_FALSE_COLOUR:
        colours = st.radio("Show tiles in", core.COLOUR_CHOICES, horizontal=True,
                           format_func={"rgb": "True colour", "false": "False colour"}.get,
                           help="false colour shows near-infrared as red, so plants look red and water dark")
    if not core.MS_COMPLETE:
        st.caption(core.MS_NOTE)
    query = st.text_input("Query / start tile (id or index)", "ES21560")
    text = st.text_input("Text query (CLIP)", "", placeholder="e.g. a river",
                         help='sent to CLIP as "a satellite photo of ..."')
    with st.expander("Which tiles"):
        subset = st.radio("Subset", core.SUBSETS, horizontal=True,
                          help="top = the best tiles over ALL 27,000 for the query or text")
        n = st.number_input("Number of tiles", 1, 27000, 400)
        classes = st.multiselect("Only these classes (none = all)", CLASSES)
        seed = st.number_input("Seed", 0, 10_000, 0)
    with st.expander("Grid size and layout"):
        rows = st.number_input("Rows (0 = auto)", 0, 200, 0)
        cols = st.number_input("Columns (0 = auto)", 0, 200, 0)
        tile = st.select_slider("Tile size (px)", [16, 24, 32, 40, 48, 56, 64], 32)
        layout_method = st.radio("Map for ordering 'layout'", core.LAYOUT_METHODS, horizontal=True)

tab_grid, tab_maps, tab_findings = st.tabs(["Grid", "Maps", "Findings"])

# ---------------------------------------------------------------- grid + chosen tile
with tab_grid:
    try:
        grid, summary, notes, classes_line, seconds = cached_grid(
            int(n), subset, tuple(classes), int(seed), ordering, scan, feature, w, query or None,
            text or None, layout_method, int(rows) or None, int(cols) or None, int(tile))
    except core.GridOptionError as e:
        st.error(str(e))
        st.stop()

    left, right = st.columns([3, 2], gap="large")
    with right:
        st.subheader("Chosen tile")
        st.text_input("Type a tile id and press Enter (or click a tile in the grid)", key="typed",
                      placeholder="ES11865", on_change=use_typed_id)
        if st.session_state.get("typed_error"):
            st.error(st.session_state["typed_error"])
        nb_feature = st.selectbox("Neighbours by", core.FEATURE_CHOICES, index=core.FEATURE_CHOICES.index("clip"),
                                  help="hybrid uses the weight w")
        far = core.HAS_LOCATIONS and st.checkbox(
            f"Ignore tiles within {core.FAR_KM} km",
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
        st.markdown(f"**{summary}** ({seconds:.2f} s to build; cached afterwards)")
        for note in notes:
            st.caption(f"note: {note}")
        if classes_line:
            st.caption(classes_line)
        st.caption("Outlines: **orange** = chosen tile, **blue** = its neighbours (if in the grid). "
                   f"Hover a tile for its id and class. *{core.SCORE_NOTE}*")

    with right:
        if chosen is None:
            st.info("Click a tile in the grid, or type an id.")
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
                              caption=f"{nb['rank']} · {nb['similarity']:.3f}", width="stretch")
            st.markdown(core.neighbour_table(nbs))

# ---------------------------------------------------------------- maps and findings
with tab_maps:
    st.markdown("Every tile's CLIP embedding squeezed into 2D; one class highlighted per panel. "
                "**Maps suggest structure; they do not prove it** (Lecture 6).")
    for method, path in core.map_figures().items():
        st.image(str(path), caption=method.upper(), width="stretch")

with tab_findings:
    st.markdown(core.findings_text())
