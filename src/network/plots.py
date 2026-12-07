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
    topologies = ("Complete", "ER", "BA")
    # topologies = ("Complete",)
    if set(sweep["topology"].unique()) != set(topologies):
        raise ValueError(f"Baseline sweep must contain these topologies: {topologies}.")
    adoption_values = np.sort(sweep["initial_adoption"].unique())
    infrastructure_values = np.sort(sweep["initial_infrastructure"].unique())

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMG_DIR / "figure1_baseline_tipping.png"

    adoption_spacing = (
        adoption_values[1] - adoption_values[0] if len(adoption_values) > 1 else 1.0
    )
    infrastructure_spacing = (
        infrastructure_values[1] - infrastructure_values[0]
        if len(infrastructure_values) > 1 else 1.0
    )
    figure, axes = plt.subplots(
        1, len(topologies), figsize=(5 * len(topologies), 5), sharex=True,
        sharey=True, squeeze=False, constrained_layout=True,
    )
    axes = axes[0]
    for axis, topology in zip(axes, topologies):
        heatmap = (
            sweep[sweep["topology"] == topology]
            .pivot(index="initial_adoption", columns="initial_infrastructure",
                   values="mean_final_adoption")
            .reindex(index=adoption_values, columns=infrastructure_values)
        )
        if heatmap.isna().any().any():
            plt.close(figure)
            raise ValueError(f"Incomplete baseline sweep for {topology}.")
        image = axis.imshow(
            heatmap.to_numpy(),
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
        axis.set_xlabel("Initial infrastructure $I_0$")
        axis.set_title(topology)
    axes[0].set_ylabel("Initial EV adoption $X_0$")
    colorbar = figure.colorbar(image, ax=axes)
    colorbar.set_label("Mean final EV adoption fraction $X^*$")
    infrastructure_line = np.linspace(0.0, 1.0, 101)
    threshold = BASELINE_STATUS_QUO_PAYOFF / (
        BASELINE_COORDINATION_PAYOFF
        + INFRASTRUCTURE_FEEDBACK_SENSITIVITY * infrastructure_line
    )
    axes[0].plot(
        infrastructure_line,
        threshold,
        color="silver",
        linestyle="--",
        linewidth=1.5,
        label="Instantaneous threshold",
    )
    axes[0].legend(loc="upper right", framealpha=0.9)
    figure.suptitle("Baseline tipping landscape")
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


def plot_combined_policy_thresholds(summary: pd.DataFrame) -> Path:
    """Plot empirical success probabilities for the combined policy grid."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for axis, column, title in (
        (axes[0], "success_probability", "Final adoption >= 50%"),
        (axes[1], "durable_transition_probability", "Durable adoption >= 90%"),
    ):
        grid = summary.pivot(
            index="subsidy_level", columns="infrastructure_increment_level", values=column
        ).sort_index().sort_index(axis=1)
        image = axis.imshow(grid.to_numpy(), origin="lower", aspect="auto",
                            cmap="viridis", vmin=0.0, vmax=1.0)
        axis.set_xticks(range(len(grid.columns)), labels=[f"{x:g}" for x in grid.columns])
        axis.set_yticks(range(len(grid.index)), labels=[f"{x:g}" for x in grid.index])
        axis.set_xlabel("Infrastructure addition per step")
        axis.set_ylabel("Temporary subsidy")
        axis.set_title(title)
        for row in range(len(grid.index)):
            for col in range(len(grid.columns)):
                value = grid.iloc[row, col]
                axis.text(col, row, f"{value:.0%}", ha="center", va="center",
                          color="white" if value < 0.5 else "black")
    figure.colorbar(image, ax=axes, label="Probability across replications")
    figure.suptitle("Combined policy: empirical success landscape")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMG_DIR / "figure4_combined_policy_thresholds.png"
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    return output_path


def plot_separate_policy_thresholds(runs: pd.DataFrame) -> Path:
    """Plot every replication's final adoption at each policy intensity."""
    baseline = runs[runs["policy"] == "Baseline"]
    if baseline.empty:
        raise ValueError("Expected baseline runs in the policy threshold results.")
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True,
                                constrained_layout=True)
    for axis, policy, title in (
        (axes[0], "Temporary payoff subsidy", "Temporary payoff subsidy"),
        (axes[1], "Infrastructure capital shock", "Infrastructure shock"),
    ):
        policy_runs = runs[runs["policy"] == policy]
        if policy_runs.empty:
            plt.close(figure)
            raise ValueError(f"No runs found for {policy}.")
        points = pd.concat([baseline, policy_runs])
        intensities = sorted(points["intensity"].unique())
        for position, intensity in enumerate(intensities):
            values = (
                points[points["intensity"] == intensity]
                .sort_values("replication")["final_adoption"]
                .to_numpy(dtype=float)
            )
            offsets = np.linspace(-0.3, 0.3, len(values)) if len(values) > 1 else [0]
            axis.scatter(position + np.asarray(offsets), values, s=12, alpha=0.45,
                         color="#2474A6", linewidths=0)
        axis.axhline(0.5, color="#666666", linestyle="--", linewidth=1,
                     label="50% adoption reference")
        axis.set_xticks(range(len(intensities)), labels=[f"{level:g}" for level in intensities])
        axis.set_title(title)
        axis.set_xlabel("Policy intensity (0 = baseline)")
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Final EV adoption fraction")
    axes[1].legend(loc="best")
    figure.suptitle("Final adoption by policy intensity (one point per replication)")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMG_DIR / "figure5_separate_policy_thresholds.png"
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    return output_path
