"""Shared academic plotting defaults; see the root AGENTS.md."""
import matplotlib as mpl

COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00')
CHARCOAL = '#333333'


def apply_style():
    mpl.rcParams.update({
        'font.family': 'serif', 'font.serif': ['STIXGeneral'],
        'mathtext.fontset': 'stix', 'text.usetex': False,
        'font.size': 9, 'axes.labelsize': 10, 'axes.titlesize': 10,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'text.color': CHARCOAL, 'axes.labelcolor': CHARCOAL,
        'xtick.color': CHARCOAL, 'ytick.color': CHARCOAL,
        'axes.edgecolor': CHARCOAL, 'axes.linewidth': .7,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.prop_cycle': mpl.cycler(color=COLORS),
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'savefig.dpi': 300,
        'lines.linewidth': 1.5, 'lines.markersize': 5,
        'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'image.cmap': 'cividis',
    })
