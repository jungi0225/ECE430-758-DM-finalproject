"""Shared look of the report figures (paper/figs/*.pdf).

Colours: blue = CNN policy, orange = Transformer policy, aqua = goal region.  The three pass the
all-pairs colour-vision checks of the palette validator; orange and aqua are below 3:1 contrast on
white, so every series is also named in a legend or a direct label and every value is in a table.
Text is always ink-coloured, grids are solid hairlines.
"""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent                       # improve/
FIGS = ROOT.parent / "paper" / "figs"    # where the report's figures go
FIGS.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
MUTED = "#8c8c8c"
COL = {"cnn": BLUE, "trf": ORANGE}
NAME = {"cnn": "CNN", "trf": "Transformer"}
TEXT_WIDTH = 5.5                         # inches, NeurIPS text block

_LIB = pathlib.Path("/usr/share/fonts/truetype/liberation")
_family = "DejaVu Sans"
if (_LIB / "LiberationSans-Regular.ttf").exists():
    for f in _LIB.glob("LiberationSans-*.ttf"):
        fm.fontManager.addfont(str(f))
    _family = "Liberation Sans"

plt.rcParams.update({
    "font.family": _family, "font.size": 7.0, "axes.titlesize": 7.6, "axes.labelsize": 7.0,
    "xtick.labelsize": 6.6, "ytick.labelsize": 6.6, "legend.fontsize": 6.6,
    "axes.unicode_minus": True, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "xtick.minor.size": 0, "ytick.minor.size": 0,
    "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.axisbelow": True, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "legend.frameon": False, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})


def clean(ax, grid="y"):
    """Open frame: left and bottom spines only, hairline grid on one axis."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid)


def panel_title(ax, letter, text, x=0.0, y=1.045):
    """Bold letter + plain title, left-aligned above the axes."""
    ax.text(x, y, f"({letter}) ", transform=ax.transAxes, fontsize=7.6, fontweight="bold", color=INK, va="bottom", ha="left")
    ax.text(x, y, f"      {text}", transform=ax.transAxes, fontsize=7.6, color=INK, va="bottom", ha="left")


def errdot(ax, x, m, lo, hi, color, ms=4.4, lw=1.0, z=4, horizontal=False):
    """Point estimate with a 95 % interval: thin whisker, dot with a surface ring."""
    if horizontal:
        ax.plot([lo, hi], [x, x], "-", color=color, lw=lw, zorder=z, solid_capstyle="butt")
        ax.plot([m], [x], "o", color=color, ms=ms, mec=SURF, mew=0.7, zorder=z + 1)
    else:
        ax.plot([x, x], [lo, hi], "-", color=color, lw=lw, zorder=z, solid_capstyle="butt")
        ax.plot([x], [m], "o", color=color, ms=ms, mec=SURF, mew=0.7, zorder=z + 1)


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf", dpi=300, metadata={"CreationDate": None})   # no timestamp: same bytes on every run
    fig.savefig(FIGS / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", FIGS / f"{name}.pdf")
