"""The house style of the paper's figures: the Okabe-Ito palette, 8-9 pt text, no tight bounding box.

Every figure is authored at the width the paper prints it and saved with no tight bounding box, so the
PDF page is exactly the figure size and the paper places it at scale 1.000: the point sizes set here are
the sizes on the page.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colour-blind-safe categorical palette.
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}

# The same method keeps its colour across plots. Substrate and tuning shapes may carry separate information.
METHOD_COLOR = {
    "wald": OKABE_ITO["blue"],
    "bellman": OKABE_ITO["vermillion"],
    "hoeffding": OKABE_ITO["orange"],
    "maurer_pontil": OKABE_ITO["purple"],
    "prpl_eb": OKABE_ITO["sky"],
    "hedged": OKABE_ITO["black"],
    "ge": OKABE_ITO["yellow"],
    "catoni": OKABE_ITO["green"],
    "calibrated": "#303030",
}
METHOD_MARKER = {"wald": "o", "bellman": "s", "calibrated": "D"}
METHOD_LABEL = {"bellman": "Bellman fiber", "prpl_eb": "PrPl-EB"}

# Grey for reference, target and theory guide lines.
REF = "#555555"

# The text block of the paper: article class with one-inch margins on letter paper, 6.5 in.
TEXT_WIDTH_IN = 6.5


def apply_style() -> None:
    """Install the shared rcParams (every size is at least 8 pt at the printed size)."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.4,
            "axes.grid": False,
            "savefig.dpi": 200,
            "savefig.bbox": None,
            "pdf.fonttype": 42,
        }
    )
