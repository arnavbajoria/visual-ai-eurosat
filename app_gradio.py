"""
app_gradio.py  -  Gradio front end (Gradio 6.x) for the EuroSAT visual explorer.

Run from the project folder (virtual environment active):   python app_gradio.py
then open http://127.0.0.1:7860 . The app is LOCAL ONLY (no share link).

Thin front end: every grid, check and neighbour list comes from visual_ai_core.py (shared with
native_python.py and app_streamlit.py). Layout follows Coding Demo 05 (gr.Blocks, rows, columns).
Gradio 6 changes vs the course demos (Gradio 4/5): theme/css go to launch(), not gr.Blocks();
show_download_button etc. became buttons=[...]. Images use format="png" (the default is lossy webp,
which blurs 64 px tiles).
"""

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")      # no usage statistics sent

import gradio as gr

import visual_ai_core as core
from config import CLASSES

ORDERING_HELP = ("original | random | query (most similar to the query tile first) | walk (greedy "
                 "nearest-neighbour walk from the query tile) | text (CLIP text query) | layout (UMAP/PCA map "
                 "snapped to the grid)")


# ---------------------------------------------------------------- event handlers

def build(n, subset, classes, seed, ordering, scan, feature, w, query, text, layout_method, rows, cols, tile,
          colours="rgb"):
    """Build the grid from the controls. Returns the image, a summary and the grid (kept in gr.State)."""
    try:
        result = core.make_grid(
            n=int(n) if n else None, subset=subset, classes=classes or None, seed=int(seed or 0),
            ordering=ordering, feature=feature, w=w if feature == "hybrid" else None,
            query=query or None, text=text or None, layout_method=layout_method, scan=scan,
            rows=int(rows) if rows else None, cols=int(cols) if cols else None, tile=int(tile),
            colours=colours)
    except core.GridOptionError as e:
        gr.Warning(str(e))                       # keep the previous grid instead of blanking it
        return gr.skip(), gr.skip(), gr.skip()
    lines = [f"**{result.summary}** ({result.seconds:.2f} s)"]
    lines += [f"note: {x}" for x in result.notes]
    if result.classes_line:
        lines.append(result.classes_line)
    state = {"grid": result.grid, "tile": result.tile, "gap": result.gap}
    return result.image, "  \n".join(lines), state


def show_tile(state, i, feature, w, colours="rgb", far=False):
    """Outputs for the chosen-tile panel: grid with outlines, big tile, details, neighbour gallery."""
    nbs = core.neighbours(i, feature, w, far=far)
    d = core.tile_details(i)
    same = sum(nb["same_class"] for nb in nbs)
    details = (f"### {d['id']}  ({d['class']})\n"
               + "\n".join(f"- **{k}**: {v}" for k, v in d.items() if k not in ("id", "class"))
               + f"\n\n**{same} of {len(nbs)}** nearest neighbours ({feature}{f', none within {core.FAR_KM} km' if far else ''}) "
                 f"are also {d['class']}."
               + (f"\n\nHybrid scores (w = {w:.2f}) are z-scores: how many standard deviations a tile "
                  "is above the average tile, so they can exceed 1." if feature == "hybrid" else ""))
    gallery = [(core.tile_picture(nb["index"], 128, colours), f"{nb['rank']}  ·  {nb['similarity']:.3f}") for nb in nbs]
    details += "\n\n" + core.neighbour_table(nbs)
    grid_img = None
    if state:
        grid_img = core.draw(state["grid"], state["tile"], state["gap"], chosen=i,
                             neighbour_tiles=[nb["index"] for nb in nbs], colours=colours)
    return grid_img, core.tile_picture(i, colours=colours), details, gallery, i


def keep_panel(message):
    """Show a warning pop-up and leave every output exactly as it is. (Raising gr.Error would put
    ALL outputs of the event, including the grid image, into an error state and blank them.)"""
    gr.Warning(message)
    return tuple(gr.skip() for _ in range(5))


def on_grid_click(state, feature, w, evt: gr.SelectData, colours="rgb", far=False):
    """A click on the grid image: evt.index is [x, y] in the image's own pixels (Gradio 6).
    The raw click is printed to the server log so the pixel -> tile mapping can be checked."""
    if not state or evt.index is None:
        print(f"click: index={evt.index} (no grid or outside the picture)", flush=True)
        return keep_panel("Build a grid first, then click a tile.")
    x, y = evt.index[0], evt.index[1]
    step = state["tile"] + state["gap"]
    i = core.tile_at(state["grid"], x, y, state["tile"], state["gap"])
    print(f"click: x={x} y={y} -> row {y // step}, col {x // step}, "
          f"offset in cell ({x % step}, {y % step}) -> tile {i}", flush=True)
    if i is None:
        return keep_panel("That click landed on a gap between tiles or an empty cell; the grid is unchanged.")
    return show_tile(state, i, feature, w, colours, far)


def on_tile_id(state, value, feature, w, colours="rgb", far=False):
    try:
        i = core.resolve_tile(value)
    except core.GridOptionError as e:
        return keep_panel(str(e))
    return show_tile(state, i, feature, w, colours, far)


def on_panel_option(state, chosen, feature, w, colours="rgb", far=False):
    """Another neighbour feature, the 100 km switch or other colours: redraw, nothing moves."""
    if chosen is None:
        grid_img = core.draw(state["grid"], state["tile"], state["gap"], colours=colours) if state else gr.skip()
        return grid_img, gr.skip(), gr.skip(), gr.skip(), gr.skip()
    return show_tile(state, chosen, feature, w, colours, far)


# ---------------------------------------------------------------- layout

with gr.Blocks(title="EuroSAT Visual Explorer") as demo:
    gr.Markdown("# EuroSAT Visual Explorer\n27,000 Sentinel-2 tiles (64×64 px, 10 land-use classes). "
                "**The ordering decides which tile is 1st, 2nd, ...; the scan decides which cell is 1st, "
                "2nd, ...** (Lecture 10). Click any tile to see its nearest neighbours.")
    grid_state = gr.State(None)
    chosen_state = gr.State(None)

    with gr.Tab("Grid"):
        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                ordering = gr.Dropdown(core.gg.ORDERINGS, value="query", label="Ordering", info=ORDERING_HELP)
                scan = gr.Dropdown(list(core.gg.SCANS), value="spiral", label="Scan",
                                   info="raster | zigzag (snake) | spiral (from the centre) | hilbert")
                feature = gr.Dropdown(core.FEATURE_CHOICES, value="clip", label="Feature (query and walk)")
                w = gr.Slider(0, 1, value=0.5, step=0.05, label="Hybrid weight w (1 = colour only, 0 = CLIP only)",
                              visible=False)
                query = gr.Textbox(value="ES21560", label="Query / start tile (id or index)")
                text = gr.Textbox(value="", label="Text query (CLIP)", placeholder="e.g. a river",
                                  info='sent to CLIP as "a satellite photo of ..."')
                with gr.Accordion("Which tiles", open=False):
                    subset = gr.Radio(core.SUBSETS, value="stratified", label="Subset",
                                      info="top = the best tiles over ALL 27,000 for the query or text")
                    n = gr.Number(value=400, precision=0, label="Number of tiles")
                    classes = gr.CheckboxGroup(CLASSES, label="Only these classes (none = all)")
                    seed = gr.Number(value=0, precision=0, label="Seed")
                with gr.Accordion("Grid size and layout", open=False):
                    with gr.Row():
                        rows = gr.Number(value=None, precision=0, label="Rows (empty = auto)")
                        cols = gr.Number(value=None, precision=0, label="Columns (empty = auto)")
                    tile = gr.Slider(16, 64, value=32, step=8, label="Tile size (px)")
                    layout_method = gr.Radio(core.LAYOUT_METHODS, value="umap", label="Map for ordering 'layout'")
                go = gr.Button("Build grid", variant="primary")
                colours = gr.Radio([("True colour", "rgb"), ("False colour (plants look red)", "false")], value="rgb",
                                   label="Show tiles in", visible=core.HAS_FALSE_COLOUR)
                if not core.MS_COMPLETE:
                    gr.Markdown(f"*{core.MS_NOTE}*")
            with gr.Column(scale=3):
                grid_img = gr.Image(type="pil", format="png", label="Grid (click a tile)", interactive=False,
                                    buttons=["download", "fullscreen"], height=700)
                info = gr.Markdown()
                gr.Markdown("Outlines: **orange** = chosen tile, **blue** = its neighbours (if in the grid).  \n"
                            f"*{core.SCORE_NOTE}*")
        gr.Markdown("## Chosen tile and its 10 nearest neighbours")
        with gr.Row():
            with gr.Column(scale=1, min_width=220):
                big = gr.Image(type="pil", format="png", label="Chosen tile (64 px, enlarged)", interactive=False,
                               height=220, buttons=["download"])
                with gr.Row():
                    tile_id = gr.Textbox(label="Or type a tile id", placeholder="ES11865", scale=3)
                    show = gr.Button("Show", scale=1)
                nb_feature = gr.Dropdown(core.FEATURE_CHOICES, value="clip", label="Neighbours by",
                                         info="hybrid uses the weight w")
                far = gr.Checkbox(label=f"Ignore tiles within {core.FAR_KM} km", visible=core.HAS_LOCATIONS,
                                  info="nearby tiles may share the same satellite image, light and season")
            with gr.Column(scale=2, min_width=340):
                details = gr.Markdown("Click a tile in the grid, or type an id.")
            with gr.Column(scale=3):
                gallery = gr.Gallery(label="Nearest neighbours (rank · similarity)", columns=5, format="png",
                                     height=330, object_fit="contain", buttons=["fullscreen"])

    with gr.Tab("Maps"):
        gr.Markdown("Every tile's CLIP embedding squeezed into 2D; one class highlighted per panel. "
                    "**Maps suggest structure; they do not prove it** (Lecture 6).")
        for method, path in core.map_figures().items():
            gr.Image(str(path), label=method.upper(), interactive=False, buttons=["fullscreen"])

    with gr.Tab("Findings"):
        gr.Markdown(core.findings_text())

    # ---- events
    controls = [n, subset, classes, seed, ordering, scan, feature, w, query, text, layout_method, rows, cols, tile,
                colours]
    panel = [grid_img, big, details, gallery, chosen_state]
    go.click(build, controls, [grid_img, info, grid_state], api_name="build_grid")
    feature.change(lambda f: gr.Slider(visible=f == "hybrid"), feature, w)
    options = [nb_feature, w, colours, far]
    grid_img.select(on_grid_click, [grid_state, *options], panel)
    show.click(on_tile_id, [grid_state, tile_id, *options], panel)
    tile_id.submit(on_tile_id, [grid_state, tile_id, *options], panel)
    for control in (nb_feature, colours, far):
        control.change(on_panel_option, [grid_state, chosen_state, *options], panel)
    demo.load(build, controls, [grid_img, info, grid_state])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False, theme=gr.themes.Soft(),
                footer_links=["gradio", "settings"])
