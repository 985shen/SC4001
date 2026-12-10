"""Shared color figure style and deterministic exports."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Dark series colors, with black labels and distinct markers/line styles.
MODEL_COLORS = {"audio": "#174A7E", "text": "#B45309", "fusion": "#166534"}
TRAIN_COLOR = "#174A7E"
VALIDATION_COLOR = "#B45309"
TEST_COLOR = "#166534"
CONFUSION_CMAP = "Blues"



def setup():
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in ("Arial", "Liberation Sans", "DejaVu Sans")
                 if name in available), "sans-serif")
    plt.rcParams.update({
        "font.family": font, "font.size": 10, "axes.titlesize": 10,
        "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 10, "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "lines.linewidth": 1.25,
    })
    return font


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ("png", "pdf"):
        path = directory / f"{name}.{suffix}"
        kwargs = {"metadata": {"CreationDate": None, "ModDate": None}} if suffix == "pdf" else {}
        fig.savefig(path, dpi=300, **kwargs)
        paths.append(path.name)
    plt.close(fig)
    return paths
