"""Paper-ready figure style (CVPR / ICCV geometry, LaTeX typography, PDF + PNG).

Typography is Computer Modern -- the LaTeX font -- through matplotlib's bundled fonts, so
figures match a LaTeX paper without a TeX installation. Set ``SOFTTWINBENCH_USETEX=1`` to render
all text with a real LaTeX toolchain instead (needs ``latex``, ``cm-super``, ``dvipng``).

    from softtwinbench.viz.style import figure, save, C
    fig, ax = figure(width="column")
    ax.plot(x, y, color=C["ours"])
    save(fig, "figures/result")          # -> figures/result.pdf + figures/result.png

Colours are Paul Tol's colour-blind-safe "bright" scheme.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

C = {
    "ours": "#4477AA",        # blue -- the highlighted method
    "red": "#EE6677",
    "green": "#228833",
    "yellow": "#CCBB44",
    "cyan": "#66CCEE",
    "purple": "#AA3377",
    "grey": "#BBBBBB",
    "dark": "#222222",
}
PALETTE = [C[k] for k in ("ours", "red", "green", "yellow", "cyan", "purple", "grey")]
TYPE = {"body": 8, "small": 7, "tiny": 6, "title": 8}
#: CVPR column / text widths in inches.
WIDTH = {"column": 3.25, "text": 6.875}


def apply_style() -> None:
    logging.getLogger("fontTools").setLevel(logging.ERROR)     # silence cmr10 metadata warnings
    usetex = os.environ.get("SOFTTWINBENCH_USETEX", "0") == "1"
    mpl.rcParams.update({
        "text.usetex": usetex,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "cmr10"] if usetex else ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": TYPE["body"], "axes.titlesize": TYPE["title"], "axes.labelsize": TYPE["body"],
        "xtick.labelsize": TYPE["small"], "ytick.labelsize": TYPE["small"],
        "legend.fontsize": TYPE["small"], "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.prop_cycle": mpl.cycler(color=PALETTE), "axes.titlepad": 3.0, "axes.labelpad": 2.0,
        "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": 0.3, "grid.linewidth": 0.4,
        "grid.linestyle": "--",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.2, "lines.markersize": 4.0,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def figure(ncols: int = 1, nrows: int = 1, width="column", height: float | None = None, **kw):
    """``plt.subplots`` sized for a paper column (``column`` / ``text`` / inches)."""
    apply_style()
    w = WIDTH[width] if isinstance(width, str) else float(width)
    h = height if height is not None else 2.0 * nrows
    kw.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, figsize=(w, h), **kw)


def deg(x: float) -> str:
    """Degree string that renders in both mathtext and LaTeX."""
    return rf"${x:+.0f}^\circ$"


def panel_label(ax, letter: str, x: float = 0.03, y: float = 0.97, color: str = "white") -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=TYPE["small"], color=color,
            va="top", ha="left")


def save(fig, path, formats=("pdf", "png")) -> None:
    """Save as PDF (vector) + PNG (300 dpi); pass ``path`` without extension."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(p.with_suffix(f".{fmt}"))
    plt.close(fig)
