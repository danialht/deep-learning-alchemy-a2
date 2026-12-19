"""Plot P2(c) validation-loss regret and learning rates from cached W&B histories."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SCHEDULES = {"wsd0.2": "WSD · 20% final cooldown", "cos": "Cosine decay"}
SCHEDULE_STYLES = {"wsd0.2": "-", "cos": "--"}
FLOORS = {0.0: "#0072B2", 0.5: "#D55E00"}
INK = "#333333"
DIP_SHADE = "#e6eaf0"


def tokens_per_update(run):
    config = run["config"]
    batch = config["batch_size"]
    context = config["train_dataset"]["context_length"]
    if config["num_train_sequences"] % batch or config["num_epochs"] != 1:
        raise ValueError(f"Expected one epoch of full batches for {run['run_id']}")
    return batch * context


def losses_by_token(run):
    batch_tokens = tokens_per_update(run)
    return {
        (row["optimizer_step"] + 1) * batch_tokens: float(row["val_loss"])
        for row in run["history"] if row["val_loss"] is not None
    }


def regret_curves(cache):
    runs = {run["run_id"]: run for run in cache["runs"]}
    controls = {schedule: runs[run_id] for schedule, run_id in cache["controls"].items()}
    curves = {}
    for run in runs.values():
        config = run["config"]
        dip = config["lr_dip"]
        if dip is None:
            continue
        schedule = config["lr_schedule"]
        control = controls[schedule]
        observed, reference = losses_by_token(run), losses_by_token(control)
        if observed.keys() != reference.keys():
            raise ValueError(f"Training-token grid differs for {run['run_id']} and {control['run_id']}")
        dips = tuple(tuple(dip[i:i + 4]) for i in range(0, len(dip), 4))
        floor = dips[0][3]
        if any(spec[3] != floor for spec in dips):
            raise ValueError(f"Expected the same LR floor across dips for {run['run_id']}")
        tokens = sorted(observed)
        key = schedule, len(dips), floor
        if key in curves:
            raise ValueError(f"Multiple runs for {key}")
        curves[key] = {
            "run_id": run["run_id"],
            "control_id": control["run_id"],
            "dips": dips,
            "tokens_per_update": tokens_per_update(run),
            "points": [(n, observed[n], reference[n], observed[n] - reference[n]) for n in tokens],
        }
    return curves


def scientific_label(value):
    mantissa, exponent = f"{value:+.2e}".split("e")
    return rf"${mantissa}\times 10^{{{int(exponent)}}}$"


def plot_regret(curves, lr_histories):
    fig, axes = plt.subplots(3, 3, sharex=True, sharey="row", figsize=(9.6, 6.4))
    fig.subplots_adjust(left=0.123, bottom=0.13, right=0.985, top=0.84, wspace=0.14, hspace=0.41)
    for row, (schedule, title) in enumerate(SCHEDULES.items()):
        axes[row, 0].set_ylabel(title)
        for col, count in enumerate((1, 2, 3)):
            ax = axes[row, col]
            shallow, deep = curves[schedule, count, 0.5], curves[schedule, count, 0.0]
            if [dip[:3] for dip in shallow["dips"]] != [dip[:3] for dip in deep["dips"]]:
                raise ValueError(f"Dip windows differ within panel {(schedule, count)}")
            budget_m = deep["points"][-1][0] / 1e6
            for start, _, end, _ in deep["dips"]:
                ax.axvspan(start * budget_m, end * budget_m, color=DIP_SHADE, linewidth=0)
            ax.axhline(0, color="#666666", linewidth=0.85, linestyle=":")
            for label_x, (floor, color) in zip((0.55, 0.85), FLOORS.items()):
                curve = curves[schedule, count, floor]
                tokens, _, _, regret = np.array(curve["points"]).T
                ax.plot(tokens / 1e6, regret, color=color, linewidth=1.3, linestyle=SCHEDULE_STYLES[schedule])
                ax.text(label_x, -0.26, scientific_label(regret[-1]), color=color, fontsize=9, ha="center",
                        va="center", transform=ax.transAxes)
            ax.text(0.145, -0.26, "Final regret", fontsize=9, ha="left",
                    va="center", transform=ax.transAxes)
            if row == 0:
                ax.set_title(f"{count} {'dip' if count == 1 else 'dips'}", fontweight="bold")

    regret_limits = [ax.get_ylim() for ax in axes[:2, 0]]
    for ax in axes[:2, 0]:
        ax.set_ylim(min(lo for lo, _ in regret_limits), max(hi for _, hi in regret_limits))
    for col, count in enumerate((1, 2, 3)):
        ax = axes[2, col]
        deep = curves["wsd0.2", count, 0.0]
        budget_m = deep["points"][-1][0] / 1e6
        for start, _, end, _ in deep["dips"]:
            ax.axvspan(start * budget_m, end * budget_m, color=DIP_SHADE, linewidth=0)
        for schedule, style in SCHEDULE_STYLES.items():
            rates_by_floor = {}
            for floor in FLOORS:
                curve = curves[schedule, count, floor]
                rows = lr_histories[curve["run_id"]]
                by_step = {
                    row["optimizer_step"] + 1: row["learning_rate"]
                    for row in rows if row["learning_rate"] is not None
                }
                steps, rates = np.array(sorted(by_step.items())).T
                tokens_m = steps * curve["tokens_per_update"] / 1e6
                rates_by_floor[floor] = rates * 1e3
            shared = rates_by_floor[0.0] == rates_by_floor[0.5]
            ax.plot(tokens_m, np.where(shared, rates_by_floor[0.0], np.nan),
                    color=INK, linewidth=1.25, linestyle=style)
            for floor, color in FLOORS.items():
                ax.plot(tokens_m, np.where(shared, np.nan, rates_by_floor[floor]),
                        color=color, linewidth=1.25, linestyle=style)
    axes[2, 0].set_ylabel("Learning rate ($\\times 10^{-3}$)")
    axes[2, 0].set_ylim(-0.08, 3.22)
    axes[2, 0].set_yticks(range(4))
    axes[2, 0].set_xlim(0, budget_m * 1.023)
    axes[2, 0].xaxis.set_major_locator(MultipleLocator(200))
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.55)
        ax.set_axisbelow(True)

    handles = [
        Line2D([], [], color=color, label=f"{floor:g}× LR at dip bottom")
        for floor, color in FLOORS.items()
    ]
    handles.extend((
        Line2D([], [], color=INK, linestyle=SCHEDULE_STYLES["wsd0.2"], label="WSD"),
        Line2D([], [], color=INK, linestyle=SCHEDULE_STYLES["cos"], label="Cosine"),
        Patch(facecolor=DIP_SHADE, label="Dip and rewarm"),
        Line2D([], [], color="#666666", linestyle=":", label="No-dip control"),
    ))
    fig.legend(handles=handles, ncols=6, loc="upper center", bbox_to_anchor=(0.5, 0.922), frameon=False)
    fig.suptitle("P2(c)  Validation-loss regret after learning-rate dips", y=0.973, fontsize=12, fontweight="bold")
    fig.supxlabel("Training tokens (millions)", x=0.554, y=0.066)
    regret_center = (axes[0, 0].get_position().y1 + axes[1, 0].get_position().y0) / 2
    fig.text(0.031, regret_center, "Validation-loss regret", va="center", ha="center", rotation=90, fontsize=12)
    fig.text(
        0.5, 0.024, "Regret is dip-run loss minus matched control loss at equal token counts. "
        "Negative values favor the dip.\nGray learning-rate segments are shared by both dip depths.",
        ha="center", fontsize=8,
    )
    return fig


def plot_single_wsd_dip_size(curves):
    shallow = curves["wsd0.2", 1, 0.5]
    deep = curves["wsd0.2", 1, 0.0]
    start, bottom, end, _ = deep["dips"][0]
    budget_m = deep["points"][-1][0] / 1e6
    reduction = (0, 50, 100)
    final_regret = np.array([0.0, shallow["points"][-1][-1], deep["points"][-1][-1]])
    fig, ax = plt.subplots(figsize=(6.9, 3.25))
    fig.subplots_adjust(left=0.136, right=0.955, bottom=0.27, top=0.76)
    fig.suptitle("P2(c)  Final regret versus dip size", y=0.97, fontsize=12, fontweight="bold")
    fig.text(
        0.545, 0.855,
        f"WSD with a 20% final cooldown · one dip from {start:.0%} to {end:.0%} "
        f"of training, bottom at {bottom:.0%}",
        ha="center",
    )
    ax.axhline(0, color="#666666", linewidth=0.85, linestyle=":")
    ax.plot(reduction, final_regret * 1e3, color=FLOORS[0.0], linewidth=1.4)
    for drop, value, offset in zip(reduction, final_regret, (7, -7, 7)):
        ax.annotate(
            scientific_label(value) if value else "0",
            (drop, value * 1e3), xytext=(0, offset), textcoords="offset points",
            ha="center", va="bottom" if offset > 0 else "top", color=INK,
        )
    ax.set(
        xlabel="Dip size (% drop from plateau learning rate)",
        ylabel="Final regret ($\\times 10^{-3}$)",
        xlim=(-6, 108),
        ylim=(-0.85, 3.70),
        xticks=reduction,
        xticklabels=("0% (control)", "50%", "100%"),
    )
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.55)
    ax.set_axisbelow(True)
    fig.text(
        0.545, 0.045,
        f"Validation-loss differences at {budget_m:g}M tokens relative to the no-dip control. "
        "The line connects evaluated settings.",
        ha="center", fontsize=8,
    )
    return fig


def main():
    cache = json.loads((RESULTS / "p2c_wandb_history.json").read_text())
    lr_cache = json.loads((RESULTS / "p2c_wandb_learning_rates.json").read_text())
    lr_histories = {run["run_id"]: run["history"] for run in lr_cache["runs"]}
    curves = regret_curves(cache)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    })
    plot_dir = ROOT / "plots"
    plot_dir.mkdir(exist_ok=True)
    for stem, fig in (
        ("p2c_regret", plot_regret(curves, lr_histories)),
        ("p2c_single_wsd_dip_size", plot_single_wsd_dip_size(curves)),
    ):
        for suffix in ("png", "pdf"):
            fig.savefig(plot_dir / f"{stem}.{suffix}", dpi=300)
        plt.close(fig)

    with (RESULTS / "p2c_regret.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("schedule", "dip_count", "lr_floor", "run_id", "control_id",
                         "training_tokens", "val_loss", "control_val_loss", "regret"))
        for (schedule, count, floor), curve in sorted(curves.items()):
            writer.writerows(
                (schedule, count, floor, curve["run_id"], curve["control_id"], *point)
                for point in curve["points"]
            )


if __name__ == "__main__":
    main()
