"""Plot the P1(a) validation grid and training histories from saved results."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from experiments.a3_optimization.p1_mode_connectivity import (
    BRANCH_ORDER_SEEDS,
    BRANCH_STEPS,
    EXPERIMENT_KEY,
    PREFIX_STEPS,
)


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"
SHARED_MEASUREMENTS = RESULTS / "p1a_shared_measurements.json"
INK = "#333333"
MISSING = "#ededed"
SMOOTH_UPDATES = 21


def load_json(path):
    return json.loads(path.read_text())


def evaluate_checkpoints(inventory, checkpoint_dir, device):
    from experiments.a3_optimization.connectivity import checkpoint_path, measure_pairs

    names = {(row["x"], row["batch_order_seed"]): row["name"] for row in inventory["branches"]}
    pairs = [
        tuple((names[x, seed], x + y) for seed in BRANCH_ORDER_SEEDS)
        for x in PREFIX_STEPS for y in BRANCH_STEPS
    ]
    paths = [checkpoint_path(checkpoint_dir, name, step) for pair in pairs for name, step in pair]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(paths)} branch checkpoint files unavailable under "
            f"{checkpoint_dir}. First missing file: {missing[0]}"
        )

    rows = measure_pairs(pairs, model_dir=checkpoint_dir, device=device, alphas=(0.0, 1.0))
    with NamedTemporaryFile(dir=RESULTS, mode="w", delete=False) as staged:
        json.dump(rows, staged, indent=2)
        staged.write("\n")
    Path(staged.name).replace(SHARED_MEASUREMENTS)
    return rows


def validation_grids(inventory, measurements):
    branches = {(row["x"], row["batch_order_seed"]): row for row in inventory["branches"]}
    measured = {
        (row["run_a"], row["step_a"], row["run_b"], row["step_b"]): row
        for row in measurements
    }
    shape = len(BRANCH_STEPS), len(PREFIX_STEPS)
    endpoints = np.full((*shape, 2), np.nan)
    ensembles = np.full(shape, np.nan)
    for col, x in enumerate(PREFIX_STEPS):
        a, b = (branches[x, seed] for seed in BRANCH_ORDER_SEEDS)
        for row, y in enumerate(BRANCH_STEPS):
            step = x + y
            result = measured.get((a["name"], step, b["name"], step))
            if result is None:
                endpoints[row, col] = [
                    branch["endpoint_val_losses"].get(str(y), np.nan) for branch in (a, b)
                ]
                continue
            losses = dict(zip(result["alphas"], result["interpolation"]))
            endpoints[row, col] = losses[0.0], losses[1.0]
            ensembles[row, col] = result.get("ensemble", np.nan)
    return endpoints, ensembles


def annotate_grid(ax, values, labels, norm, cmap):
    display = ax.imshow(values, cmap=cmap, norm=norm, origin="lower", aspect="auto")
    ax.set_xticks(range(len(PREFIX_STEPS)), PREFIX_STEPS)
    ax.set_yticks(range(len(BRANCH_STEPS)), BRANCH_STEPS)
    ax.set_xlabel("Shared prefix updates, $x$")
    ax.set_xticks(np.arange(len(PREFIX_STEPS) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(BRANCH_STEPS) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    for (row, col), value in np.ndenumerate(values):
        color = INK
        if np.isfinite(value):
            red, green, blue, _ = cmap(norm(value))
            if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.47:
                color = "white"
        ax.text(col, row, labels[row, col], ha="center", va="center", color=color, fontsize=8)
    return display


def plot_validation(inventory, measurements):
    endpoints, ensembles = validation_grids(inventory, measurements)
    means = endpoints.mean(axis=-1)
    finite = np.concatenate((means[np.isfinite(means)], ensembles[np.isfinite(ensembles)]))
    norm = Normalize(finite.min(), finite.max())
    cmap = plt.colormaps["cividis"].with_extremes(bad=MISSING)
    endpoint_labels = np.full(means.shape, "—", dtype=object)
    ensemble_labels = np.full(ensembles.shape, "—", dtype=object)
    for row, col in zip(*np.where(np.isfinite(means))):
        endpoint_labels[row, col] = "\n".join(f"{loss:.4f}" for loss in endpoints[row, col])
    for row, col in zip(*np.where(np.isfinite(ensembles))):
        ensemble_labels[row, col] = f"{ensembles[row, col]:.4f}"

    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.65), sharey=True)
    fig.subplots_adjust(left=0.094, right=0.985, top=0.78, bottom=0.30, wspace=0.16)
    image = annotate_grid(axes[0], means, endpoint_labels, norm, cmap)
    annotate_grid(axes[1], ensembles, ensemble_labels, norm, cmap)
    axes[0].set_ylabel("Updates after fork, $y$")
    axes[0].set_title("Endpoint validation loss", fontweight="bold", pad=19)
    axes[1].set_title("Ensemble validation loss", fontweight="bold", pad=19)
    axes[0].text(0.5, 1.03, "Seeds 1 and 2, top to bottom", ha="center", transform=axes[0].transAxes)
    axes[1].text(
        0.5, 1.03, f"Equal-weight probability mixture · {np.isfinite(ensembles).sum()}/30 measured",
        ha="center", transform=axes[1].transAxes,
    )
    bar = fig.colorbar(image, cax=fig.add_axes((0.16, 0.148, 0.50, 0.022)), orientation="horizontal")
    bar.set_label("Validation loss (mean of both seeds for endpoint colors)")
    bar.outline.set_visible(False)
    fig.legend(
        handles=[Patch(facecolor=MISSING, edgecolor="none", label="Missing measurement")],
        loc="center", bbox_to_anchor=(0.817, 0.154), frameon=False,
    )
    fig.suptitle("P1(a)  Mode connectivity", fontsize=12, fontweight="bold", y=0.972)
    return fig


def plot_training(raw):
    colors = dict(zip(PREFIX_STEPS, ("#0072B2", "#D55E00", "#009E73", "#A64D88", "#9A6900", "#6555A0")))
    styles = {1: "-", 2: (0, (3, 2))}
    fig, ax = plt.subplots(figsize=(7.3, 4.1))
    fig.subplots_adjust(left=0.091, right=0.98, top=0.74, bottom=0.16)
    detail = ax.inset_axes((0.46, 0.40, 0.50, 0.50))
    for run in raw["runs"]:
        prefix = run["x"] is None
        color = INK if prefix else colors[run["x"]]
        style = "-" if prefix else styles[run["batch_order_seed"]]
        by_update = {
            row["optimizer_step"] + 1: row["train_loss"]
            for row in run["history"] if row["train_loss"] is not None
        }
        updates = np.array(sorted(by_update))
        losses = np.array([by_update[step] for step in updates])
        window = np.lib.stride_tricks.sliding_window_view(losses, SMOOTH_UPDATES)
        half_window = SMOOTH_UPDATES // 2
        median = np.median(window, axis=-1)
        for panel in (ax, detail):
            panel.plot(updates, losses, color=color, alpha=0.14, linewidth=0.45, zorder=1)
            panel.plot(
                updates[half_window:-half_window], median, color=color,
                linestyle=style, linewidth=1.05, zorder=2,
            )
    color_handles = [Line2D([], [], color=INK, label="Shared prefix")]
    color_handles.extend(Line2D([], [], color=color, label=f"$x={x}$") for x, color in colors.items())
    seed_handles = [
        Line2D([], [], color=INK, linestyle=style, label=f"Order seed {seed}")
        for seed, style in styles.items()
    ]
    fig.suptitle("P1(a)  Training loss across all 12 branches", fontsize=12, fontweight="bold", y=0.975)
    fig.legend(handles=color_handles, loc="upper center", bbox_to_anchor=(0.5, 0.898), ncols=7, frameon=False)
    fig.legend(handles=seed_handles, loc="upper center", bbox_to_anchor=(0.5, 0.839), ncols=2, frameon=False)
    ax.set(xlabel="Completed optimizer updates", ylabel="Training loss", xlim=(0, 1510))
    ax.spines[["top", "right"]].set_visible(False)
    detail.set(xlim=(200, 750), ylim=(3.45, 4.78), xticks=(250, 500, 750), yticks=(3.5, 4, 4.5))
    detail.set_title("Detail at 200–750 updates", fontsize=8, loc="left")
    detail.tick_params(labelsize=8)
    for panel in (ax, detail):
        panel.grid(axis="y", color="#e5e5e5", linewidth=0.60)
        panel.set_axisbelow(True)
    fig.text(
        0.5, 0.024,
        f"Depth-8 Transformer, AdamW with constant LR after warmup. Lines show a centered "
        f"{SMOOTH_UPDATES}-update median over faint per-update losses.",
        ha="center", fontsize=8,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--measurements", type=Path, help="P1 measure-stage JSON for these runs")
    source.add_argument("--checkpoint-dir", type=Path, help="Directory containing the 12 shared branch runs")
    parser.add_argument("--device", default="cuda", help="PyTorch device for checkpoint evaluation")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    })
    inventory = load_json(RESULTS / "p1a_wandb_endpoints.json")
    raw = load_json(RESULTS / "p1a_wandb_training.json")
    if args.checkpoint_dir:
        measurements = evaluate_checkpoints(inventory, args.checkpoint_dir, args.device)
    else:
        candidates = (SHARED_MEASUREMENTS, RESULTS / f"{EXPERIMENT_KEY}.json")
        measurement_path = args.measurements or next((path for path in candidates if path.is_file()), None)
        measurements = load_json(measurement_path) if measurement_path else []
    PLOTS.mkdir(exist_ok=True)
    for name, fig in (
        ("p1a_validation_grids", plot_validation(inventory, measurements)),
        ("p1a_training_curves", plot_training(raw)),
    ):
        for suffix in ("pdf", "png"):
            fig.savefig(PLOTS / f"{name}.{suffix}", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
