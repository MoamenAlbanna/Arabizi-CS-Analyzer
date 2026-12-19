"""Shared matplotlib style (validated categorical palette, recessive grid) + Arabic text helper."""
import matplotlib
import matplotlib.pyplot as plt

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
except ImportError:  # plotting still works, Arabic just renders unshaped
    arabic_reshaper = None

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def ar(text: str) -> str:
    """Prepare Arabic text for matplotlib.  Matplotlib >= 3.10 shapes and orders Arabic itself
    (via libraqm); older versions need arabic-reshaper + python-bidi."""
    if arabic_reshaper is None or tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10):
        return text
    return get_display(arabic_reshaper.reshape(text))


def apply():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlecolor": INK, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150,
        "savefig.bbox": "tight", "lines.linewidth": 2,
    })


apply()
