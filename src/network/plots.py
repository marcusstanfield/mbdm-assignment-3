import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from network.config import (
    BASELINE_COORDINATION_PAYOFF,
    BASELINE_STATUS_QUO_PAYOFF,
    IMG_DIR,
    INFRASTRUCTURE_FEEDBACK_SENSITIVITY,
)


def plot_baseline_heatmap(sweep: pd.DataFrame) -> Path:
    adoption_values = np.sort(sweep["initial_adoption"].unique())
    infrastructure_values = np.sort(sweep["initial_infrastructure"].unique())
    heatmap = np.full(
        (len(adoption_values), len(infrastructure_values)),
        np.nan,
        dtype=float,
    )

    adoption_lookup = {value: index for index, value in enumerate(adoption_values)}
    infrastructure_lookup = {value: index for index, value in enumerate(infrastructure_values)}
    for row in sweep.itertuples(index=False):
        heatmap[
            adoption_lookup[row.initial_adoption],
            infrastructure_lookup[row.initial_infrastructure],
        ] = row.mean_final_adoption

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMG_DIR / "figure1_baseline_tipping.png"

    adoption_spacing = (
        adoption_values[1] - adoption_values[0] if len(adoption_values) > 1 else 1.0
    )
    infrastructure_spacing = (
        infrastructure_values[1] - infrastructure_values[0]
        if len(infrastructure_values) > 1 else 1.0
    )
    figure, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    image = axis.imshow(
        heatmap,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        extent=[
            infrastructure_values[0] - infrastructure_spacing / 2,
            infrastructure_values[-1] + infrastructure_spacing / 2,
            adoption_values[0] - adoption_spacing / 2,
            adoption_values[-1] + adoption_spacing / 2,
        ],
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("Mean final EV adoption fraction $X^*$")
    axis.set_xlabel("Initial infrastructure $I_0$")
    axis.set_ylabel("Initial EV adoption $X_0$")
    axis.set_title("Complete-network tipping landscape")
    infrastructure_line = np.linspace(0.0, 1.0, 101)
    threshold = BASELINE_STATUS_QUO_PAYOFF / (
        BASELINE_COORDINATION_PAYOFF
        + INFRASTRUCTURE_FEEDBACK_SENSITIVITY * infrastructure_line
    )
    axis.plot(
        infrastructure_line,
        threshold,
        color="silver",
        linestyle="--",
        linewidth=1.5,
        label="Instantaneous threshold",
    )
    axis.legend(loc="upper right", framealpha=0.9)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    return output_path


def _plot_ensemble_panel(
    axis: plt.Axes,
    trajectories: pd.DataFrame,
    category: str,
    value: str,
    order: list[str],
    colors: dict[str, str],
    ylabel: str,
) -> None:
    for label in order:
        subset = trajectories[trajectories[category] == label]
        grouped = subset.groupby("step")[value].agg(["mean", "std"]).fillna(0.0)
        steps = grouped.index.to_numpy(dtype=int)
        mean = grouped["mean"].to_numpy(dtype=float)
        standard_deviation = grouped["std"].to_numpy(dtype=float)
        axis.plot(steps, mean, label=label, color=colors[label], linewidth=2)
        axis.fill_between(
            steps,
            np.clip(mean - standard_deviation, 0.0, 1.0),
            np.clip(mean + standard_deviation, 0.0, 1.0),
            color=colors[label],
            alpha=0.12,
            linewidth=0,
        )
    axis.set_xlabel("Simulation step")
    axis.set_ylabel(ylabel)
    axis.set_xlim(left=0)
    axis.set_ylim(-0.02, 1.02)
    axis.grid(alpha=0.2)


def plot_network_comparison(trajectories: pd.DataFrame) -> Path:
    order = ["Complete", "ER", "BA"]
    colors = {"Complete": "#565656", "ER": "#2474A6", "BA": "#D97706"}
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    _plot_ensemble_panel(
        axes[0], trajectories, "topology", "adoption", order, colors,
        "EV adoption fraction",
    )
    _plot_ensemble_panel(
        axes[1], trajectories, "topology", "infrastructure", order, colors,
        "Infrastructure level",
    )
    axes[0].set_title("Adoption")
    axes[1].set_title("Charging infrastructure")
    axes[1].legend(loc="best", frameon=False)
    figure.suptitle("Network topology near the tipping region")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMG_DIR / "figure2_network_comparison.png"
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    return output_path


def plot_policy_comparison(trajectories: pd.DataFrame) -> Path:
    scenarios = list(trajectories["scenario"].drop_duplicates())
    colors = {"Unforced baseline": "#303030"}
    subsidy_colors = ["#80B1D3", "#377EB8", "#084594"]
    shock_colors = ["#FDBB84", "#F16913", "#A63603"]
    for scenario, color in zip(
        [name for name in scenarios if name.startswith("Subsidy")],
        subsidy_colors,
    ):
        colors[scenario] = color
    for scenario, color in zip(
        [name for name in scenarios if name.startswith("Infrastructure")],
        shock_colors,
    ):
        colors[scenario] = color

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    _plot_ensemble_panel(
        axes[0], trajectories, "scenario", "adoption", scenarios, colors,
        "EV adoption fraction",
    )
    _plot_ensemble_panel(
        axes[1], trajectories, "scenario", "infrastructure", scenarios, colors,
        "Infrastructure level",
    )
    axes[0].set_title("Adoption")
    axes[1].set_title("Charging infrastructure")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    figure.suptitle("Policy intensity sweep on the BA network")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMG_DIR / "figure3_policy_comparison.png"
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path
