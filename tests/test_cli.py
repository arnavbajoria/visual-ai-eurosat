"""
tests/test_cli.py  -  checks the argument handling of native_python.py.

Run from the project folder:   python tests/test_cli.py
"""

import contextlib
import io
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the project folder

import numpy as np
from PIL import Image

import grid_generator as gg
import native_python as cli
import visual_ai_core as core

TMP = Path(tempfile.mkdtemp())


def run(*argv):
    """Run the CLI; return (exit code, printed output, error output)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(list(argv))
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


def expect_error(argv, *phrases):
    code, _, err = run(*argv)
    assert code == 2, f"{argv}: exit code {code}, expected 2"
    assert "Traceback" not in err, f"{argv}: printed a traceback"
    for phrase in phrases:
        assert phrase in err, f"{argv}: message should mention '{phrase}', got: {err.strip()}"


def test_help():
    code, out, _ = run("--help")
    assert code == 0
    for word in gg.ORDERINGS + list(gg.SCANS) + ["--query", "--text", "--w", "examples:", "not probabilities"]:
        assert word in out, f"--help does not mention {word}"


def test_friendly_errors():
    expect_error(["--ordering", "query"], "query tile", "ES21560")
    expect_error(["--ordering", "text"], "needs some text")
    expect_error(["--ordering", "text", "--text", "   "], "needs some text")
    expect_error(["--ordering", "query", "--query", "ES99999"], "not a known tile id", "ES00001")
    expect_error(["--ordering", "query", "--query", "banana"], "not a known tile id")
    expect_error(["--ordering", "query", "--query", "27000"], "out of range")
    expect_error(["--feature", "hybrid", "--w", "1.5"], "between 0 and 1")
    expect_error(["--w", "-0.1", "--feature", "hybrid"], "between 0 and 1")
    expect_error(["--classes", "River,Rivers"], "unknown class", "Rivers", "SeaLake")
    expect_error(["--n", "0"], "at least 1")
    expect_error(["--n", "400", "--rows", "10", "--cols", "10"], "too small")
    expect_error(["--rows", "0"], "rows must be at least 1")
    expect_error(["--ordering", "walk", "--n", "3000"], "limited to 2500")
    expect_error(["--ordering", "layout", "--n", "3000"], "limited to 2500")
    expect_error(["--out", str(TMP / "grid.gif")], ".png or .jpg")
    expect_error(["--tile", "2"], "tile size")
    expect_error(["--scan", "spirl"], "invalid choice", "spiral")          # argparse's own check
    expect_error(["--ordering", "similar"], "invalid choice")
    expect_error(["--n", "many"], "invalid int value")
    expect_error(["--w", "half", "--feature", "hybrid"], "invalid float value")


def test_cli_image_equals_core_functions():
    """No duplicated logic: the CLI's picture is pixel-identical to calling the core directly."""
    path = TMP / "q.png"
    code, out, _ = run("--n", "100", "--ordering", "query", "--query", "ES21560", "--scan", "spiral",
                       "--out", str(path))
    assert code == 0 and path.exists(), out
    subset = gg.select_subset(100, "stratified", 0)
    q = 21559
    if q not in subset:
        subset, _ = core.include_query(subset, q)
    rows, cols = core.grid_shape(len(subset))
    grid = gg.build_grid(subset, rows, cols, ordering="query", scan="spiral", query=q)
    assert np.array_equal(np.asarray(Image.open(path)), np.asarray(gg.render_grid(grid)))


def test_query_by_id_or_index_and_case():
    paths = [TMP / f"id{i}.png" for i in range(3)]
    for p, q in zip(paths, ["ES21560", "21559", "es21560"]):
        assert run("--n", "50", "--ordering", "query", "--query", q, "--out", str(p))[0] == 0
    a, b, c = (np.asarray(Image.open(p)) for p in paths)
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_query_tile_swapped_into_subset_keeps_n():
    """The n = 401 case: 400 tiles on 20 x 20 with a query outside the subset must still fit."""
    subset = gg.select_subset(400, "stratified", 0)
    q = next(i for i in range(27000) if i not in subset)            # a tile not in the subset
    new, swapped = core.include_query(subset, q)
    cls = gg._meta()["class_idx"].to_numpy()
    assert len(new) == 400 and q in new and swapped not in new and len(np.unique(new)) == 400
    assert np.all(np.bincount(cls[new], minlength=10) == 40), "class balance must be kept"
    qid = gg._meta().loc[q, "id"]
    code, out, err = run("--n", "400", "--rows", "20", "--cols", "20", "--ordering", "query",
                         "--query", qid, "--out", str(TMP / "swap.png"))
    assert code == 0 and "replaced" in out and "still 400 tiles" in out, out + err
    # query from a class that is not in the subset at all: replaces the last tile
    code, out, _ = run("--n", "20", "--classes", "Forest", "--ordering", "walk", "--query", "ES21560",
                       "--rows", "4", "--cols", "5", "--out", str(TMP / "swap2.png"))
    assert code == 0 and "still 20 tiles" in out, out


def test_default_grid_shape_fits():
    for n in [1, 2, 7, 50, 400, 401, 2500]:
        rows, cols = core.grid_shape(n)
        assert rows * cols >= n and abs(rows - cols) <= 1, (n, rows, cols)
    assert core.grid_shape(400, 10, None) == (10, 40)
    assert core.grid_shape(400, None, 25) == (16, 25)


def test_notes_for_ignored_options_and_output_folder():
    path = TMP / "new" / "folder" / "r.png"
    code, out, _ = run("--n", "30", "--ordering", "random", "--w", "0.3", "--text", "x",
                       "--query", "ES00001", "--out", str(path))
    assert code == 0 and path.exists()
    for phrase in ["w is ignored", "text is ignored", "query tile is ignored"]:
        assert phrase in out, f"missing note: {phrase}"


def test_image_size():
    path = TMP / "size.png"
    assert run("--n", "12", "--rows", "3", "--cols", "4", "--tile", "16", "--gap", "2",
               "--out", str(path))[0] == 0
    assert Image.open(path).size == (4 * 18 - 2, 3 * 18 - 2)


def test_top_mode():
    """--subset top: the best tiles over ALL 27,000, in rank order, same pixels as the core function."""
    expect_error(["--subset", "top", "--ordering", "walk", "--query", "ES21560"], "needs ordering query or text")
    expect_error(["--subset", "top"], "needs ordering query or text")
    expect_error(["--subset", "top", "--ordering", "query"], "query tile")
    expect_error(["--subset", "top", "--ordering", "text", "--text", "x", "--n", "27001"], "more than", "27000")
    expect_error(["--subset", "top", "--ordering", "text", "--text", "x", "--classes", "SeaLake",
                  "--n", "3001"], "more than", "3000")

    path = TMP / "top.png"
    code, out, _ = run("--subset", "top", "--ordering", "text", "--text", "a forest", "--rows", "3",
                       "--cols", "4", "--scan", "spiral", "--tile", "16", "--out", str(path))
    assert code == 0 and "best 12 of 27,000" in out and "classes:" in out, out
    grid, _, _ = gg.build_top_grid(3, 4, "spiral", text="a forest")
    expected = np.asarray(gg.render_grid(grid, tile=16, gap=1))
    assert np.array_equal(np.asarray(Image.open(path)), expected), "CLI image differs from build_top_grid"

    code, out, _ = run("--subset", "top", "--ordering", "query", "--query", "es21560", "--n", "10",
                       "--rows", "3", "--cols", "4", "--classes", "River,Highway", "--out", str(path))
    assert code == 0 and "best 10 of 5,000" in out and "2 cells stay empty" in out, out   # 2,500 River + 2,500 Highway
    shown = [part.split()[0] for part in out.split("classes: ")[1].split(",")]
    assert set(shown) <= {"River", "Highway"}, f"other classes in the top: {shown}"


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for t in tests:
        start = time.time()
        t()
        print(f"PASS  {t.__name__}  ({time.time() - start:.1f} s)")
    print(f"All {len(tests)} tests passed.")
