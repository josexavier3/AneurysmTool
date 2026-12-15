"""Computer Modern typesetting for the Bioengineering figures.

Set the canvas to the final MDPI text width. Text uses Latin Modern or CMU
Serif with Computer Modern mathematics. No external TeX installation is needed.

The blue and vermilion are darkened for contrast on white. The two evaluation domains
keep one colour each across every figure so the reader learns them once.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

# Okabe-Ito
BLACK = "#000000"
ORANGE = "#E69F00"
SKY = "#56B4E9"
GREEN = "#00775F"
YELLOW = "#F0E442"
BLUE = "#006CA5"
VERMILLION = "#BA490D"
PURPLE = "#CC79A7"
GREY = "#7F7F7F"

# Fixed domain roles, used identically in every figure.
SYNTHETIC = BLUE
PATIENT = VERMILLION
REFERENCE = BLACK
NEUTRAL = GREY

FIELD_CMAP = "viridis"
ERROR_CMAP = "magma"

# Single-column and double-column widths for Elsevier CAS, in inches.
ONE_COL = 3.54
TWO_COL = 7.48
# MDPI text block (394.4 pt). Figures drawn at this width are included at \linewidth, so
# their lettering prints at the nominal size set in use_cm_style.
TEXT_WIDTH = 394.35522 / 72.27


def use_cm_style(base_size: float = 8.0, *, fixed_width: bool = False) -> None:
    """Apply the shared style. Call once at the top of every figure script."""

    plt.rcParams.update(
        {
            # Computer Modern without LaTeX.
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": False,
            "axes.unicode_minus": False,
            # Sizes.
            "font.size": base_size,
            "axes.titlesize": base_size,
            "axes.labelsize": base_size,
            "xtick.labelsize": base_size - 1,
            "ytick.labelsize": base_size - 1,
            "legend.fontsize": base_size - 1,
            # Clean frames; no competing chartjunk.
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "axes.axisbelow": True,
            "axes.edgecolor": "#343C42",
            "axes.labelcolor": "#161C20",
            "text.color": "#161C20",
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "axes.labelpad": 3,
            "axes.titleweight": "bold",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.grid": True,
            "grid.color": "#E1E5E8",
            "grid.linewidth": 0.5,
            "grid.alpha": 1.0,
            "legend.frameon": False,
            "lines.linewidth": 1.3,
            # Vector output with embedded TrueType, never Type 3.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "figure.dpi": 150,
            "savefig.bbox": None if fixed_width else "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def panel_label(ax, letter: str, title: str | None = None, **_unused) -> None:
    """Label a panel '(a)', optionally followed by a short title, left-aligned above the axes.

    Earlier versions placed a bold 'a)' with manual offsets; those offsets are accepted and
    ignored so that older calls keep working.
    """

    ax.set_title(f"({letter})" if not title else f"({letter}) {title}", loc="left", pad=6)


def domain_legend(ax, **kwargs):
    """Legend with the fixed domain colours already applied by the caller."""

    return ax.legend(handlelength=1.6, borderaxespad=0.3, **kwargs)


def _require_within(start: float, stop: float, data) -> None:
    for values in data:
        values = np.asarray(values, dtype=float)
        if values.size and (np.nanmin(values) < start or np.nanmax(values) > stop):
            raise ValueError(f"plotted values outside the fixed axis range [{start}, {stop}]")


def fixed_axis(ax, which: str, start: float, stop: float, step: float, *data) -> None:
    """Make the x or y axis run exactly from start to stop, with a tick every step.

    Both ends are therefore labelled ticks. Every array in data must lie in [start, stop],
    so that a fixed range never hides a plotted value.
    """

    ticks = np.round(np.arange(start, stop + step / 2, step), 10)
    if not np.isclose(ticks[-1], stop):
        raise ValueError(f"[{start}, {stop}] is not a whole number of steps of {step}")
    _require_within(start, stop, data)
    getattr(ax, f"set_{which}lim")(start, stop)
    getattr(ax, f"set_{which}ticks")(ticks)


def fixed_log_axis(ax, which: str, first: int, last: int, *data) -> None:
    """Logarithmic x or y axis from 10**first to 10**last, with a tick at every decade."""

    _require_within(10.0**first, 10.0**last, data)
    getattr(ax, f"set_{which}scale")("log")
    getattr(ax, f"set_{which}lim")(10.0**first, 10.0**last)
    axis = getattr(ax, f"{which}axis")
    axis.set_major_locator(FixedLocator(10.0 ** np.arange(first, last + 1)))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_locator(NullLocator())


# Original PDFs and previews are generated alongside the scripts.
FIGURE_DIR = Path(__file__).resolve().parent
