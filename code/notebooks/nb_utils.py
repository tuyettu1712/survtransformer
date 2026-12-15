"""Shared helpers for the result notebooks in this folder.

The notebooks read only result files that the synthetic pipeline (scripts/pipeline_synthetic_run.py) wrote under
experiments/results/, and the processed synthetic tables under data/synthetic/processed/. This module holds:
- the paths of the runs of every model, so every notebook uses the same files;
- small loaders for the metric tables each run writes in its metrics/ folder;
- the report figure style (apply_style, called once by every notebook) and a helper that saves a figure under
  notebooks/figures/<topic>/ after applying the style rules to it;
- a helper that shows a table together with the definition of each of its columns.

Every number a notebook reports is computed in that notebook from these files.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

NOTEBOOK_DIR = Path(__file__).resolve().parent
CODE_DIR = NOTEBOOK_DIR.parent
PROJECT_DIR = CODE_DIR.parent
RESULTS_DIR = PROJECT_DIR / "experiments" / "results"
PROCESSED_DIR = PROJECT_DIR / "data" / "synthetic" / "processed"
FIGURE_DIR = NOTEBOOK_DIR / "figures"
GEOGRAPHY_CUSTOMER = PROJECT_DIR / "data" / "synthetic" / "geography_customer.parquet"  # written by the generator, next to the raw tables

# Run folders of the synthetic pipeline (scripts/pipeline_synthetic_run.py), one entry per model. Only these folders
# are read. step1: test predictions and metrics/ of the first predicted visit. train: training files of a neural run
# (train_log.csv, valid_predictions.npz, run_summary.json). mc: Monte Carlo chains of weekly demand (demand_wape.csv,
# demand_weekly.csv, demand_runs.csv). median: point chain on the same test customers for every model (chain_steps.csv,
# chain_dose_sets.csv); median_all: point chain of the hazard model on all test customers. The synthetic pipeline chains
# all test customers, so both point to the same folder. None means the synthetic pipeline does not produce this run
# (other alpha levels, seeds 2 and 3, the scheduled sampling mode, the hazard pilots with and without class weights).
RUN_DATE = "2026-12-14"  # date in the folder names the pipeline wrote
PIPELINE = f"{RUN_DATE}_synthetic_pipeline"
FINAL_RUNS = {
    "hazard": {
        "label": "Hazard model",
        "step1": f"{RUN_DATE}_hazard_pilot",
        "model": f"{RUN_DATE}_hazard_pilot/model",
        "heldout": None,
        "alpha_runs": {0.5: f"{RUN_DATE}_hazard_pilot", 0.6: None, 0.7: None},
        "mc": f"{RUN_DATE}_synthetic_chain_synthetic_hazard",
        "median_all": f"{RUN_DATE}_synthetic_chain_synthetic_hazard",
        "median": f"{RUN_DATE}_synthetic_chain_synthetic_hazard",
        "thresholds_b": None,
        "pilots": {"pilot_11": None, "pilot_4": None},
    },
    "transformer_ss": {
        "label": "CQ-SurvFormer (scheduled sampling)",
        "step1": None,
        "train": None,
        "mc": None,
        "median": None,
        "seeds": [None, None],
    },
    "transformer_tf": {
        "label": "CQ-SurvFormer (teacher forcing)",
        "step1": f"{PIPELINE}/results_transformer",
        "train": f"{PIPELINE}/shards/runs/transformer",
        "mc": f"{RUN_DATE}_synthetic_chain_synthetic_transformer",
        "median": f"{RUN_DATE}_synthetic_chain_synthetic_transformer",
        "seeds": [None, None],
    },
    "gru_tf": {
        "label": "GRU encoder (teacher forcing)",
        "step1": f"{PIPELINE}/results_gru",
        "train": f"{PIPELINE}/shards/runs/gru",
        "mc": f"{RUN_DATE}_synthetic_chain_synthetic_gru",
        "median": f"{RUN_DATE}_synthetic_chain_synthetic_gru",
    },
    "bottom_up": {
        "label": "Bottom-up baseline",
        "step1": f"{RUN_DATE}_synthetic_bottom_up",
        "demand": f"{RUN_DATE}_synthetic_bottom_up",
    },
    "top_down": {
        "label": "Top-down baseline",
        "demand": f"{RUN_DATE}_synthetic_top_down",
    },
}
ROW_MAP = RESULTS_DIR / PIPELINE / "map" / "row_map.parquet"  # training, validation or test part of every spell
NOT_PRODUCED = "not produced by the synthetic pipeline"

MODEL_ORDER = ["bottom_up", "top_down", "hazard", "gru_tf", "transformer_tf", "transformer_ss"]
# Report style: Okabe-Ito colours (safe for colour-blind readers); each model has its own colour, line style and marker.
PALETTE = ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]  # for series that are not models, in this order
MODEL_COLORS = {
    "hazard": "#D55E00",  # vermillion
    "transformer_ss": "#0072B2",  # blue
    "transformer_tf": "#009E73",  # bluish green
    "gru_tf": "#CC79A7",  # reddish purple
    "top_down": "#E69F00",  # orange
    "bottom_up": "#56B4E9",  # sky blue
}
MODEL_LINES = {  # line style and marker of each model in line charts (None: no marker)
    "hazard": ("-", "o"),
    "transformer_ss": ("--", "s"),
    "transformer_tf": ("-.", "^"),
    "gru_tf": ((0, (3, 1, 1, 1, 1, 1)), "D"),
    "top_down": (":", None),
    "bottom_up": ((0, (1, 3)), None),
}
SERIES_LINES = ["-", "--", "-.", (0, (3, 1, 1, 1, 1, 1)), ":", (0, (1, 3))]  # line styles of non-model series, with PALETTE
TRUTH_COLOR = "#000000"  # observed or true series: solid black, line width 2
REFERENCE_COLOR = "#7F7F7F"  # reference lines: dotted, with a text label
GRID_COLOR = "#D9D9D9"
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("white_to_blue", ["#FFFFFF", "#0072B2"])  # heat maps
SEED_WIDTH = {1: 2.0, 2: 1.0, 3: 1.0}  # seeds of one model share its colour; seed 1 is drawn thick
FIG_WIDTH, FIG_HEIGHT, FIG_MAX_HEIGHT = 6.5, 3.6, 8.0  # inches: full page width; small multiples up to 8 inches high


def run_path(relative: str | None) -> Path | None:
    """Return the absolute path of a run folder or file under experiments/results/, or None.

    Input: a path relative to experiments/results/ (from FINAL_RUNS) or None.
    Output: the absolute Path, or None when the input is None or the path does not exist yet.
    Example: run_path("2026-12-13_hazard_main_predict") -> .../experiments/results/2026-12-13_hazard_main_predict
    """
    if relative is None:
        return None
    path = RESULTS_DIR / relative
    return path if path.exists() else None


def skipped(what: str) -> None:
    """Print that a part of a notebook is skipped because the synthetic pipeline does not produce its run.

    Example: skipped("seeds 2 and 3") prints "not produced by the synthetic pipeline: seeds 2 and 3".
    """
    print(f"{NOT_PRODUCED}: {what}")


def final_path(model: str, kind: str) -> Path | None:
    """Return the path of one kind of final run (step1, mc, median, demand, model) for a model, or None.

    Example: final_path("hazard", "mc") -> the Monte Carlo folder of the hazard model.
    """
    return run_path(FINAL_RUNS.get(model, {}).get(kind))


def read_metric(model: str, name: str, kind: str = "step1") -> pd.DataFrame | None:
    """Read metrics/<name>.csv of a model's final run, with a column ``model`` and the run folder in ``source``.

    Input: model key, metric file name without .csv (for example "timing_ci"), run kind.
    Output: a DataFrame, or None when the run or the file is not there yet.
    Example: read_metric("transformer_ss", "c_index") -> one row with c_index, ci_low, ci_high.
    """
    folder = final_path(model, kind)
    if folder is None:
        return None
    path = folder / "metrics" / f"{name}.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path)
    table.insert(0, "model", model)
    table["source"] = str(path.relative_to(PROJECT_DIR))
    return table


def read_run_file(model: str, kind: str, file_name: str) -> pd.DataFrame | None:
    """Read a CSV file at the top of a final run folder (for example demand_wape.csv), with model and source.

    Example: read_run_file("hazard", "mc", "demand_wape.csv").
    """
    folder = final_path(model, kind)
    if folder is None or not (folder / file_name).exists():
        return None
    table = pd.read_csv(folder / file_name)
    table.insert(0, "model", model)
    table["source"] = str((folder / file_name).relative_to(PROJECT_DIR))
    return table


def read_json(relative: str) -> dict | None:
    """Read a JSON file under experiments/results/, or return None when it is missing."""
    path = run_path(relative)
    return json.loads(path.read_text()) if path is not None else None


def stack(models, reader) -> pd.DataFrame:
    """Call reader(model) for each model and stack the tables that exist, in MODEL_ORDER.

    Example: stack(MODEL_ORDER, lambda m: read_metric(m, "c_index")).
    """
    tables = [reader(m) for m in MODEL_ORDER if m in models]
    tables = [t for t in tables if t is not None]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def missing(models, reader) -> list[str]:
    """List the models for which reader(model) finds no file, to mark them as not produced in a table."""
    return [m for m in MODEL_ORDER if m in models and reader(m) is None]


def save_figure(fig, topic: str, name: str, note: str | None = None) -> Path:
    """Apply the report style rules to a figure (style_figure), save it as figures/<topic>/<name>.png and return the path.

    The notebook then shows the saved PNG file through a Markdown link, so the image is not embedded in the notebook.

    Input: a matplotlib figure, the topic folder (for example "03_dose_thresholds"), a file name without .png, and an
    optional note under the x labels.
    Output: the path relative to code/, to print under the figure.
    """
    folder = FIGURE_DIR / topic
    os.makedirs(folder, exist_ok=True)
    path = folder / f"{name}.png"
    style_figure(fig, note)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)  # the notebook shows the saved file instead of a second, embedded copy of the image
    try:
        from IPython.display import Markdown, display
        display(Markdown(f"![{name}](figures/{topic}/{name}.png)"))
    except ImportError:
        pass
    return path.relative_to(CODE_DIR)


def show_table(table: pd.DataFrame, definitions: dict[str, str], digits: int = 3) -> pd.DataFrame:
    """Print the definition of every column, then return the table rounded for display.

    Input: a table and a dict {column: definition}. A column without a definition raises an error, so no
    table is shown without its columns defined.
    Output: the rounded table (the last expression of a cell displays it).
    """
    undefined = [c for c in table.columns if c not in definitions]
    if undefined:
        raise ValueError(f"Columns without a definition: {undefined}")
    for column in table.columns:
        print(f"- {column}: {definitions[column]}")
    return table.round(digits)


def label(model: str) -> str:
    """Return the label of a model for tables and legends, for example 'Hazard model'."""
    return FINAL_RUNS[model]["label"]


def apply_style() -> str:
    """Set the report style for every figure of the notebook; call once after the imports. Returns the font used.

    Serif font (CMU Serif or Computer Modern Roman when installed, else DejaVu Serif); title 11 pt bold, axis labels
    10 pt, ticks and legend 9 pt; Okabe-Ito colours with one line style per series; light grey dotted horizontal grid;
    no top or right spine; white background; 6.5 x 3.6 inches; PNG at 300 dpi.
    Example: nb.apply_style() -> "DejaVu Serif" on a computer without the Computer Modern fonts.
    """
    from cycler import cycler
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("CMU Serif", "Computer Modern Roman") if f in installed), "DejaVu Serif")
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [font, "DejaVu Serif"], "mathtext.fontset": "cm",
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "legend.frameon": False, "figure.titlesize": 11, "figure.titleweight": "bold",
        "figure.figsize": (FIG_WIDTH, FIG_HEIGHT), "figure.dpi": 110, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white",
        "axes.grid": True, "axes.grid.axis": "y", "grid.linestyle": ":", "grid.color": GRID_COLOR, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#000000", "axes.labelcolor": "#000000",
        "xtick.color": "#000000", "ytick.color": "#000000", "text.color": "#000000",
        "axes.prop_cycle": cycler(color=PALETTE) + cycler(linestyle=SERIES_LINES),
        "lines.linewidth": 1.4, "lines.markersize": 4, "errorbar.capsize": 3, "patch.linewidth": 0.6,
    })
    return font


def fig_size(rows: int = 1, height: float | None = None) -> tuple[float, float]:
    """Figure size in inches at full page width: 3.6 high for one row of panels, 6.0 for two, 8.0 for three or more.

    Example: plt.subplots(2, 2, figsize=nb.fig_size(2)) -> (6.5, 6.0). A given height is kept between 3.6 and 8.
    """
    if height is None:
        height = {1: FIG_HEIGHT, 2: 6.0}.get(rows, FIG_MAX_HEIGHT)
    return (FIG_WIDTH, float(min(max(height, FIG_HEIGHT), FIG_MAX_HEIGHT)))


def line_style(model: str, **extra) -> dict:
    """Keyword arguments of ax.plot for a model: its colour, line style, marker and report name.

    Example: ax.plot(x, y, **nb.line_style("gru_tf")) draws a reddish purple dash-dot-dot line with diamonds.
    """
    ls, marker = MODEL_LINES[model]
    out = {"color": MODEL_COLORS[model], "linestyle": ls, "marker": marker, "label": label(model)}
    out.update(extra)
    return out


def marker(model: str) -> str:
    """Marker of a model for scatter plots (a circle for the baselines, which have no line marker)."""
    return MODEL_LINES[model][1] or "o"


def reference_line(ax, value: float, text: str, axis: str = "y", at_start: bool = False, height: float = 0.995,
                   left: bool = False) -> None:
    """Dotted grey reference line with a short label at its right (or top) end, for example 'Reliability threshold (0.70)'.

    at_start=True puts the label of a horizontal line at its left end; height places the label of a vertical line
    (share of the axis height) and left=True writes it left of the line, so labels of nearby lines do not overlap.
    """
    from matplotlib import transforms
    if axis == "y":
        line = ax.axhline(value, color=REFERENCE_COLOR, linestyle=":", linewidth=1.0, zorder=1)
        tr = transforms.blended_transform_factory(ax.transAxes, ax.transData)
        note = ax.text(0.005 if at_start else 0.995, value, text, transform=tr, ha="left" if at_start else "right", va="bottom",
                       fontsize=8, color=REFERENCE_COLOR)
    else:
        line = ax.axvline(value, color=REFERENCE_COLOR, linestyle=":", linewidth=1.0, zorder=1)
        tr = transforms.blended_transform_factory(ax.transData, ax.transAxes)
        note = ax.text(value, height, text + " " if left else " " + text, transform=tr, ha="right" if left else "left", va="top",
                       fontsize=8, color=REFERENCE_COLOR)
    line._report_reference = note._report_reference = True


def diagonal_line(ax, text: str, at: tuple = (0.97, 0.9)) -> None:
    """Dotted grey line y = x from 0 to 1, with a short label (top right end at `at`), for example 'Perfect calibration'."""
    (line,) = ax.plot([0, 1], [0, 1], color=REFERENCE_COLOR, linestyle=":", linewidth=1.0, zorder=1)
    note = ax.text(at[0], at[1], text, ha="right", va="top", fontsize=8, color=REFERENCE_COLOR)
    line._report_reference = note._report_reference = True


def number_format(values) -> str:
    """Format of value labels: thousands separators for large values, three decimals for shares and scores."""
    import numpy as np
    top = np.nanmax(np.abs(np.asarray(values, float))) if len(values) else 0.0
    return "{:,.0f}" if top >= 100 else ("{:.3f}" if top <= 1 else "{:.2f}")


def series_values(ax, series, gap: float = 10.0) -> None:
    """Write the values of several short series (at most 5 points each) without overlap.

    Every label sits right of its point, in the colour of its series; at each x the labels are pushed apart
    vertically to at least `gap` points, with a thin grey leader line when a label moved. The x axis gets room on the
    right for the labels of the last point. Input: series = list of (x values, y values, colour).
    Example: three models at chain steps 1, 2 and 3.
    """
    fig = ax.figure
    low, high = ax.get_xlim()
    ax.set_xlim(low, high + (high - low) * 0.1)
    fig.canvas.draw()
    points = {}
    for xs, ys, color in series:
        for x, y in zip(xs, ys):
            if y == y:
                points.setdefault(x, []).append((float(y), color))
    fmt = number_format([y for v in points.values() for y, _ in v])
    to_points = 72.0 / fig.dpi
    for x, own in points.items():
        own = sorted(own)
        pix = [ax.transData.transform((x, y))[1] * to_points for y, _ in own]
        pos = list(pix)
        for _ in range(50):  # push neighbours apart until every pair is at least `gap` points apart
            moved = False
            for i in range(1, len(pos)):
                if pos[i] - pos[i - 1] < gap:
                    shift = (gap - (pos[i] - pos[i - 1])) / 2
                    pos[i - 1] -= shift
                    pos[i] += shift
                    moved = True
            if not moved:
                break
        for (y, color), p0, p1 in zip(own, pix, pos):
            dy = p1 - p0
            arrow = {"arrowstyle": "-", "color": REFERENCE_COLOR, "lw": 0.4} if abs(dy) > 2 else None
            ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(6, dy), ha="left", va="center", fontsize=8,
                        color=color, arrowprops=arrow)


def _same_color(a, b) -> bool:
    from matplotlib.colors import to_hex
    try:
        return to_hex(a, keep_alpha=False).lower() == to_hex(b, keep_alpha=False).lower()
    except (ValueError, TypeError):
        return False


def _model_of(color) -> str | None:
    return next((m for m, c in MODEL_COLORS.items() if _same_color(color, c)), None)


def _restyle_lines(ax) -> list:
    """Give every line the style of its series; return the short series (at most 5 points) that get value labels."""
    import numpy as np
    short, dense = [], False
    data_lines = [ln for ln in ax.lines if not getattr(ln, "_report_reference", False) and ln.get_transform() is ax.transData
                  and ln.get_linestyle() != "None"]
    for line in ax.lines:
        if getattr(line, "_report_reference", False):
            continue
        x, y = line.get_xdata(), line.get_ydata()
        dashed_black = _same_color(line.get_color(), "#000000") and line.get_linestyle() not in ("-", "None") and len(x) == 2
        if line.get_transform() is not ax.transData or dashed_black:  # axhline, axvline, or a dashed black diagonal
            line.set(color=REFERENCE_COLOR, linestyle=":", linewidth=1.0, zorder=1)
            continue
        model = _model_of(line.get_color())
        name = str(line.get_label())
        named_other = not name.startswith("_") and not any(name.startswith(label(m)) for m in MODEL_COLORS)
        if model is not None and (named_other or (len(data_lines) == 1 and name.startswith("_"))):
            model = None  # a series that is not a model, drawn in a palette colour
        points_only = line.get_linestyle() == "None"
        if points_only and (line.get_marker() in ("_", "|") or line.get_markersize() >= 8):
            continue  # error bar caps, and chosen points drawn large on purpose
        if model is not None:
            ls, mk = MODEL_LINES[model]
            if not points_only:
                line.set_linestyle(ls)
            if mk is not None and len(x) <= 12:
                line.set(marker=mk, markersize=4, markerfacecolor=MODEL_COLORS[model], markeredgecolor=MODEL_COLORS[model])
            elif not points_only:
                line.set_marker("None")
        elif _same_color(line.get_color(), TRUTH_COLOR) and not points_only:
            line.set(linestyle="-", linewidth=2.0, marker="None")
        elif len(data_lines) == 1 and not points_only:
            line.set_linestyle("-")  # the only series of the chart
        if len(x) > 5 and not points_only:
            dense = True
        if 1 <= len(x) <= 5 and np.issubdtype(np.asarray(x).dtype, np.number) and ax.get_yscale() == "linear" and line.get_label() != "_nolegend_":
            short.append((list(x), list(y), line.get_color()))
    for patch in ax.patches:  # step histograms: the line style of the model
        model = _model_of(patch.get_edgecolor())
        if model is not None and not patch.get_fill():
            patch.set_linestyle(MODEL_LINES[model][0])
    if dense:
        return []  # a dense curve is on the chart: no value labels (the table holds the numbers)
    for coll in ax.collections:  # confidence bands at 20% opacity
        if coll.__class__.__name__ in ("PolyCollection", "FillBetweenPolyCollection") and coll.get_alpha() is not None:
            coll.set_alpha(0.2)
    return short


def _bar_values(ax) -> None:
    """Values at the end of the bars (8 pt); centred in stacked bars; turned upright on narrow bars.

    No labels on histograms, or when the bars are too narrow for an upright label (the table holds the numbers).
    """
    from matplotlib.container import BarContainer
    containers = [c for c in ax.containers if isinstance(c, BarContainer)]
    n_bars = sum(len(c) for c in containers)
    if not containers or any(len(c) > 20 for c in containers):
        return
    box = ax.get_window_extent()
    vertical = containers[0].orientation == "vertical"
    pitch = (box.width if vertical else box.height) * 72.0 / ax.figure.dpi / n_bars  # points per bar
    if pitch < 11:
        return
    values = [p.get_height() if c.orientation == "vertical" else p.get_width() for c in containers for p in c]
    fmt = number_format(values)
    stacked = any((p.get_y() if c.orientation == "vertical" else p.get_x()) != 0 for c in containers for p in c)
    rotation = 90 if (vertical and pitch < 36) else 0
    for c in containers:
        ax.bar_label(c, labels=[fmt.format(v) if v == v else "" for v in c.datavalues], fontsize=8, padding=2,
                     label_type="center" if stacked else "edge", rotation=rotation)
    if containers[0].orientation == "vertical" and not stacked and ax.get_yscale() == "linear":
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + (high - low) * (0.18 if rotation else 0.08))  # room for the labels
    elif containers[0].orientation == "vertical" and not stacked:
        low, high = ax.get_ylim()
        ax.set_ylim(low, high * (8 if rotation else 3))  # log scale: room for the labels
    elif containers[0].orientation == "horizontal" and ax.get_xscale() == "linear":
        low, high = ax.get_xlim()
        ax.set_xlim(low, high + (high - low) * 0.12)


def _thousands(ax) -> None:
    """Thousands separators on numeric axes with values of 1,000 or more, for example 900,000."""
    from matplotlib.ticker import FuncFormatter, NullFormatter, ScalarFormatter
    for axis, scale, lim in ((ax.yaxis, ax.get_yscale(), ax.get_ylim()), (ax.xaxis, ax.get_xscale(), ax.get_xlim())):
        if scale == "linear" and isinstance(axis.get_major_formatter(), ScalarFormatter) and max(abs(lim[0]), abs(lim[1])) >= 1000:
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        elif scale == "log":
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())


def style_figure(fig, note: str | None = None) -> None:
    """Apply the report rules to a finished figure; save_figure calls it, so every saved figure follows them.

    - lines of a model get its line style and marker, the observed series a solid black line of width 2, and
      axhline, axvline and dashed diagonals become dotted grey reference lines;
    - bars and short lines (at most 5 points) get value labels that do not overlap;
    - axes with values of 1,000 or more get thousands separators;
    - several panels get the letters (a), (b), ...;
    - the legends of all panels become one legend below the figure, centred, without a frame.
    Input: a matplotlib figure, and an optional note printed small under the x labels (for example "Last week partial").
    """
    panels = [ax for ax in fig.axes if ax.get_label() != "<colorbar>" and ax.axison]
    seen = {}
    for ax in fig.axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if not lab.startswith("_") and lab not in seen:
                seen[lab] = h
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    for k, ax in enumerate(panels):
        short = _restyle_lines(ax)
        own_texts = [t for t in ax.texts if not getattr(t, "_report_reference", False)]
        if short and len(short) <= 4 and len(panels) <= 3 and not own_texts:
            series_values(ax, short)
        if not own_texts:
            _bar_values(ax)
        _thousands(ax)
        if ax.get_xlabel() in ("Epoch", "Chain step"):
            from matplotlib.ticker import MaxNLocator
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(panels) > 1:
            title = ax.get_title()
            if not title.startswith("("):
                ax.set_title(f"({chr(97 + k)}) {title}".strip(), fontsize=ax.title.get_fontsize() if title else 10, fontweight="bold")
    fig.set_size_inches(FIG_WIDTH, min(fig.get_size_inches()[1], FIG_MAX_HEIGHT))
    fig.tight_layout()
    height = fig.get_size_inches()[1]
    y = 0.0
    if note:
        fig.text(0.5, y, note, ha="center", va="top", fontsize=8, color=REFERENCE_COLOR)
        y -= 0.2 / height
    if seen:
        n = len(seen)
        longest = max(len(lab) for lab in seen)
        fit = max(1, int((FIG_WIDTH * 72 - 20) / (longest * 5.0 + 45)))  # columns that fit the page width at 9 pt
        ncol = min(n if n <= 3 else (n + 1) // 2, fit)
        fig.legend(list(seen.values()), list(seen), loc="upper center", bbox_to_anchor=(0.5, y - 0.02 / height), ncol=ncol,
                   frameon=False, handlelength=2.8, columnspacing=1.4)


def train_path(model: str) -> Path | None:
    """Return the training folder of a neural run (train_log.csv, valid_predictions.npz), or None.

    The real runs keep training files and test metrics in one folder; the synthetic pipeline writes them to two
    folders, so this falls back to the step-1 folder when no ``train`` entry is set.
    """
    runs = FINAL_RUNS.get(model, {})
    return run_path(runs["train"]) if "train" in runs else final_path(model, "step1")
