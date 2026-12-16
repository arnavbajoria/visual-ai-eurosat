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
from findings_tour import DEFAULTS, FINDINGS, STOPS, controls_for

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
    gallery = [(core.tile_picture(nb["index"], 128, colours),
                core.neighbour_caption(nb)) for nb in nbs]
    details += ("\n\n<details><summary>Similarity and distance of each neighbour</summary>\n\n"
                + core.neighbour_table(nbs) + f"\n\n{core.SCORE_NOTE}\n\n</details>")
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


# ---------------------------------------------------------------- findings tour

def show_stop(number):
    """Everything on the tour page for stop `number` (0, 1, ...)."""
    stop = STOPS[number]
    words = (f"Stop {number + 1} of {len(STOPS)}\n\n## {stop['title']}\n\n{stop['finding']}\n\n"
             f"**What to look for.** {stop['look']}")
    return (number, words, str(FINDINGS / stop["picture"]), gr.Button(interactive=number > 0),
            gr.Button(interactive=number < len(STOPS) - 1),
            gr.Button(value=stop["button"] or "", visible=stop["preset"] is not None))


def preset_values(number):
    """The value of every control for this stop's live grid, in the order of CONTROL_NAMES."""
    values = controls_for(STOPS[number])
    if values["colours"] not in core.COLOUR_CHOICES:
        values["colours"] = "rgb"                              # false colour needs the optional data
    return [gr.Slider(value=values["w"], visible=values["feature"] == "hybrid") if name == "w" else values[name]
            for name in CONTROL_NAMES]


def show_preset_tile(state, value, feature, w, colours, far):
    """After a tour button: show the stop's tile, or leave the panel alone if it has none."""
    return on_tile_id(state, value, feature, w, colours, far) if value else tuple(gr.skip() for _ in range(5))


# ---------------------------------------------------------------- look

def make_theme():
    """The shared light look. Gradio keeps a separate "_dark" copy of every setting and picks one from
    the computer's settings; making both copies equal gives the same page everywhere."""
    font = ["system-ui", "-apple-system", "Segoe UI", "sans-serif"]
    theme = gr.themes.Base(font=font, font_mono=["ui-monospace", "Menlo", "monospace"]).set(
        body_background_fill="#ffffff", body_text_color=core.INK, background_fill_primary="#ffffff",
        background_fill_secondary=core.PANEL, border_color_primary=core.LINE, block_background_fill="#ffffff",
        block_border_color=core.LINE, block_shadow="none", block_title_text_color=core.INK,
        block_title_text_weight="600", block_label_background_fill="#ffffff", block_label_text_color=core.INK,
        block_label_shadow="none", input_background_fill="#ffffff", input_border_color=core.LINE, input_border_width="1px",
        body_text_color_subdued="#586660", block_info_text_color="#586660",
        button_primary_background_fill=core.ACCENT, button_primary_background_fill_hover="#17543d",
        button_primary_text_color="#ffffff", button_secondary_background_fill=core.PANEL,
        button_secondary_text_color=core.INK, slider_color=core.ACCENT, color_accent=core.ACCENT,
        checkbox_background_color_selected=core.ACCENT, checkbox_border_color_selected=core.ACCENT,
        checkbox_label_background_fill=core.PANEL, checkbox_label_background_fill_selected="#dcebe4",
        checkbox_label_text_color_selected=core.INK, link_text_color=core.ACCENT)
    for name in [n for n in vars(theme) if n.endswith("_dark")]:
        setattr(theme, name, getattr(theme, name.removesuffix("_dark"), getattr(theme, name)))
    return theme


# ---------------------------------------------------------------- layout

def options_of(labels, keys=None):
    """(shown name, value) pairs for a Gradio menu."""
    return [(labels[k], k) for k in (keys or labels)]


# neighbours: five equal columns that always fit, and small captions
CSS = """
#tile-grid .image-container {padding-top: 38px}            /* keeps the full-screen and download buttons off the tiles */
#neighbours .grid-container {grid-template-columns: repeat(5, minmax(0, 1fr)) !important}
#neighbours .caption-label {font-size: 11px; padding: 1px 4px; max-width: 100%}
"""

with gr.Blocks(title="EuroSAT Visual Explorer", fill_width=True) as demo:
    gr.Markdown("# EuroSAT Visual Explorer\n" + core.INTRO)
    grid_state = gr.State(None)
    chosen_state = gr.State(None)
    stop_state = gr.State(0)

    with gr.Tabs(selected="tour") as tabs:
        with gr.Tab("Findings tour", id="tour"):
            with gr.Row():
                with gr.Column(scale=1, min_width=320):
                    stop_words = gr.Markdown()
                    with gr.Row():
                        back = gr.Button("Back")
                        forward = gr.Button("Next", variant="primary")
                    open_grid = gr.Button(visible=False)
                with gr.Column(scale=2, min_width=420):
                    stop_picture = gr.Image(type="filepath", format="png", show_label=False, interactive=False,
                                            buttons=["fullscreen"])
            with gr.Accordion("All findings, with methods and limitations", open=False):
                gr.Markdown(core.findings_text())

        with gr.Tab("Grid", id="grid"):
            with gr.Row():
                with gr.Column(scale=2, min_width=260):
                    ordering = gr.Dropdown(options_of(core.ORDERING_LABELS), value=DEFAULTS["ordering"],
                                           label="Order: which tile comes first",
                                           info=core.ORDERING_HELP[DEFAULTS["ordering"]])
                    scan = gr.Dropdown(options_of(core.SCAN_LABELS), value=DEFAULTS["scan"],
                                       label="Scan: how the order fills the grid")
                    feature = gr.Dropdown(options_of(core.FEATURE_LABELS, core.FEATURE_CHOICES), value="clip",
                                          label="Compare tiles by", info="used by the first two orders")
                    w = gr.Slider(0, 1, value=0.5, step=0.05, visible=False,
                                  label="Hybrid weight (1 = colour only, 0 = CLIP only)")
                    query = gr.Textbox(value=DEFAULTS["query"], label="Query tile (id or index)")
                    text = gr.Textbox(value="", label="Text to match", placeholder="e.g. a river",
                                      info='sent to CLIP as "a satellite photo of ..."')
                    go = gr.Button("Build grid", variant="primary")
                    colours = gr.Radio(options_of(core.COLOUR_LABELS), value="rgb", label="Show tiles in",
                                       info=core.COLOUR_HELP, visible=core.HAS_FALSE_COLOUR)
                    if not core.MS_COMPLETE:
                        gr.Markdown(f"*{core.MS_NOTE}*")
                    with gr.Accordion("Which tiles", open=False):
                        subset = gr.Radio(options_of(core.SUBSET_LABELS), value="stratified", label="Take")
                        n = gr.Number(value=400, precision=0, label="Number of tiles")
                        classes = gr.CheckboxGroup(CLASSES, label="Only these classes (none = all)")
                        seed = gr.Number(value=0, precision=0, label="Seed")
                    with gr.Accordion("Grid size", open=False):
                        with gr.Row():
                            rows = gr.Number(value=0, precision=0, label="Rows (0 = auto)")
                            cols = gr.Number(value=0, precision=0, label="Columns (0 = auto)")
                        tile = gr.Slider(16, 64, value=32, step=8, label="Tile size (px)")
                        layout_method = gr.Radio([(m.upper(), m) for m in core.LAYOUT_METHODS], value="umap",
                                                 label="Map for the 2D map order")
                with gr.Column(scale=5, min_width=420):
                    grid_img = gr.Image(elem_id="tile-grid", type="pil", format="png", show_label=False, interactive=False,
                                        buttons=["download", "fullscreen"])
                    gr.Markdown("**Orange** outline: the chosen tile. **Blue**: its neighbours, if they are in the grid.")
                    info = gr.Markdown()
                with gr.Column(scale=4, min_width=380):
                    with gr.Row():
                        tile_id = gr.Textbox(label="Click a tile in the grid, or type its id", placeholder="ES11865",
                                             scale=3)
                        show = gr.Button("Show", scale=1, min_width=70)
                    nb_feature = gr.Dropdown(options_of(core.FEATURE_LABELS, core.FEATURE_CHOICES), value="clip",
                                             label="Find neighbours by")
                    far = gr.Checkbox(label=f"Ignore tiles within {core.FAR_KM} km", visible=core.HAS_LOCATIONS,
                                      info="nearby tiles may share the same satellite image, light and season")
                    with gr.Row():
                        big = gr.Image(type="pil", format="png", show_label=False, interactive=False, height=200,
                                       min_width=180, buttons=[])
                        details = gr.Markdown("Click a tile in the grid to see what it resembles.", min_height=200)
                    gr.Markdown("**Its 10 nearest neighbours**, most similar first (✗ = another class)")
                    gallery = gr.Gallery(show_label=False, columns=5, format="png", height="auto", elem_id="neighbours",
                                         object_fit="contain", buttons=[])

        with gr.Tab("Maps", id="maps"):
            gr.Markdown("CLIP's description of every tile, squeezed into two dimensions. Each panel highlights one "
                        "class. **Maps suggest structure; they do not prove it** (Lecture 6).")
            for method, path in core.map_figures().items():
                gr.Image(str(path), label=method.upper(), interactive=False, buttons=["fullscreen"])

    # ---- events
    controls = [n, subset, classes, seed, ordering, scan, feature, w, query, text, layout_method, rows, cols, tile,
                colours]
    panel = [grid_img, big, details, gallery, chosen_state]
    options = [nb_feature, w, colours, far]
    go.click(build, controls, [grid_img, info, grid_state], api_name="build_grid")
    feature.change(lambda f: gr.Slider(visible=f == "hybrid"), feature, w)
    ordering.change(lambda o: gr.Dropdown(info=core.ORDERING_HELP[o]), ordering, ordering)
    grid_img.select(on_grid_click, [grid_state, *options], panel)
    show.click(on_tile_id, [grid_state, tile_id, *options], panel)
    tile_id.submit(on_tile_id, [grid_state, tile_id, *options], panel)
    for control in (nb_feature, colours, far):      # .input = changed by the visitor, not by a tour button
        control.input(on_panel_option, [grid_state, chosen_state, *options], panel)

    tour_page = [stop_state, stop_words, stop_picture, back, forward, open_grid]
    back.click(lambda k: show_stop(max(k - 1, 0)), stop_state, tour_page)
    forward.click(lambda k: show_stop(min(k + 1, len(STOPS) - 1)), stop_state, tour_page)
    by_name = {"ordering": ordering, "scan": scan, "feature": feature, "w": w, "query": query, "text": text,
               "subset": subset, "n": n, "classes": classes, "seed": seed, "rows": rows, "cols": cols, "tile": tile,
               "layout_method": layout_method, "colours": colours, "nb_feature": nb_feature, "far": far,
               "chosen": tile_id}
    CONTROL_NAMES = list(by_name)
    (open_grid.click(preset_values, stop_state, list(by_name.values()))
     .then(build, controls, [grid_img, info, grid_state])
     .then(show_preset_tile, [grid_state, tile_id, *options], panel)
     .then(lambda: gr.Tabs(selected="grid"), None, tabs))
    demo.load(build, controls, [grid_img, info, grid_state])
    demo.load(show_stop, stop_state, tour_page)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False, theme=make_theme(), css=CSS, footer_links=["gradio", "settings"],
                allowed_paths=[str(FINDINGS)])
