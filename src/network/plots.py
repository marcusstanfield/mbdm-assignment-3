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
    axes[1].legend(loc="center right", frameon=True, framealpha=0.95)
    figure.suptitle("Network topology near the tipping region")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMG_DIR / "figure2_network_comparison.png"
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    return output_path


def plot_policy_comparison(trajectories: pd.DataFrame) -> Path:
    baseline = trajectories[trajectories["policy"] == "Baseline"]
    if baseline.empty:
        raise ValueError("Expected an unforced baseline.")

    policies = (
        ("Temporary payoff subsidy", "Subsidy", "Blues"),
        ("Infrastructure capital shock", "Infrastructure shock", "Oranges"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(15, 9))
    figure.subplots_adjust(right=0.79, top=0.91, wspace=0.28, hspace=0.32)
    for row, (policy, label, palette) in enumerate(policies):
        policy_runs = trajectories[trajectories["policy"] == policy]
        if policy_runs.empty:
            plt.close(figure)
            raise ValueError(f"No trajectories found for {policy}.")

        levels = sorted(policy_runs["intensity"].unique())
        level_labels = {level: f"{level:.2f}" for level in levels}
        colors = {"Baseline": "#303030"}
        palette_colors = plt.colormaps[palette](np.linspace(0.35, 0.9, len(levels)))
        colors.update({
            level_labels[level]: color
            for level, color in zip(levels, palette_colors)
        })
        order = ["Baseline", *(level_labels[level] for level in levels)]
        panel_data = pd.concat([baseline, policy_runs]).copy()
        panel_data["plot_label"] = panel_data["intensity"].map(level_labels)
        panel_data.loc[panel_data["policy"] == "Baseline", "plot_label"] = "Baseline"

        for column, value, measure, ylabel in (
            (0, "adoption", "EV adoption", "EV adoption fraction"),
            (1, "infrastructure", "Charging infrastructure", "Infrastructure level"),
        ):
            axis = axes[row, column]
            _plot_ensemble_panel(
                axis, panel_data, "plot_label", value, order, colors, ylabel,
            )
            axis.set_title(f"{label}: {measure}")

        handles, labels = axes[row, 0].get_legend_handles_labels()
        figure.legend(
            handles, labels, title=policy, loc="center left",
            bbox_to_anchor=(0.81, 0.75 - row * 0.5), ncol=2, frameon=False,
            fontsize=8,
        )
    figure.suptitle("Policy intensity sweep on the BA network")
    return _save_additional_figure(figure, "figure3_policy_comparison.png")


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
    output_path = IMG_DIR / "figure3c_separate_policy_thresholds.png"
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    return output_path


def _save_additional_figure(figure: plt.Figure, filename: str) -> Path:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMG_DIR / filename
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _final_trajectories(trajectories: pd.DataFrame, category: str) -> pd.DataFrame:
    return (
        trajectories.sort_values("step")
        .groupby([category, "seed"], sort=False, as_index=False)
        .tail(1)
    )


def _paired_changes(
    runs: pd.DataFrame, reference: pd.DataFrame, group_columns: list[str]
) -> pd.DataFrame:
    """Match each scenario to its reference on seed, requiring complete pairs."""
    groups = runs[group_columns].drop_duplicates()
    expected = groups.merge(reference[["seed", "final_adoption"]], how="cross")
    pairs = expected.merge(
        runs[group_columns + ["seed", "final_adoption"]],
        on=group_columns + ["seed"],
        how="outer",
        suffixes=("_reference", ""),
        validate="one_to_one",
        indicator=True,
    )
    if not (pairs["_merge"] == "both").all():
        raise ValueError("Each scenario must contain the same seeds as the reference.")
    pairs["change"] = pairs["final_adoption"] - pairs["final_adoption_reference"]
    return pairs


def _wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("Success counts must be between zero and a positive total.")
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * np.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def plot_network_distributions(trajectories: pd.DataFrame) -> Path:
    finals = _final_trajectories(trajectories, "topology")
    order = ["Complete", "ER", "BA"]
    figure, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for position, topology in enumerate(order):
        values = finals[finals["topology"] == topology].sort_values("seed")["adoption"]
        if values.empty:
            plt.close(figure)
            raise ValueError(f"No trajectories found for {topology}.")
        offsets = np.linspace(-0.25, 0.25, len(values))
        axis.scatter(position + offsets, values, s=14, alpha=0.45, color="#2474A6")
        axis.plot([position - 0.3, position + 0.3], [values.mean()] * 2,
                  color="#D97706", linewidth=2)
    axis.axhline(0.5, color="#666666", linestyle="--", label="50% success threshold")
    axis.set_xticks(range(len(order)), order)
    axis.set_ylabel("Final EV adoption fraction")
    axis.set_ylim(-0.02, 1.02)
    axis.set_title("Final adoption by network (orange = mean)")
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    return _save_additional_figure(figure, "figure2a_network_final_distributions.png")


def plot_network_phase(trajectories: pd.DataFrame) -> Path:
    colors = {"Complete": "#565656", "ER": "#2474A6", "BA": "#D97706"}
    figure, axis = plt.subplots(figsize=(7, 6), constrained_layout=True)
    for topology, color in colors.items():
        subset = trajectories[trajectories["topology"] == topology]
        if subset.empty:
            plt.close(figure)
            raise ValueError(f"No trajectories found for {topology}.")
        for _, run in subset.groupby("seed", sort=False):
            run = run.sort_values("step")
            axis.plot(run["infrastructure"], run["adoption"], color=color, alpha=0.04)
        mean = subset.groupby("step")[["infrastructure", "adoption"]].mean()
        axis.plot(mean["infrastructure"], mean["adoption"], color=color,
                  linewidth=2.5, label=f"{topology} mean")
        axis.scatter(mean["infrastructure"].iloc[0], mean["adoption"].iloc[0],
                     color=color, marker="o", s=35)
        axis.scatter(mean["infrastructure"].iloc[-1], mean["adoption"].iloc[-1],
                     color=color, marker="s", s=35)
    axis.set(xlabel="Infrastructure level", ylabel="EV adoption fraction",
             xlim=(-0.02, 1.02), ylim=(-0.02, 1.02),
             title="Network phase trajectories (circle = start, square = end)")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    return _save_additional_figure(figure, "figure2b_network_phase.png")


def _plot_policy_success(runs: pd.DataFrame, filename: str, title: str) -> Path:
    baseline = runs[runs["policy"] == "Baseline"]
    if baseline.empty:
        raise ValueError("Expected an unforced baseline.")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True,
                                constrained_layout=True)
    policies = ("Temporary payoff subsidy", "Infrastructure capital shock")
    for axis, policy in zip(axes, policies):
        selected = pd.concat([baseline, runs[runs["policy"] == policy]])
        if not (selected["policy"] == policy).any():
            plt.close(figure)
            raise ValueError(f"No runs found for {policy}.")
        stats = selected.groupby("intensity")["success"].agg(["sum", "count"])
        probabilities = stats["sum"] / stats["count"]
        intervals = [_wilson_interval(int(row["sum"]), int(row["count"]))
                     for _, row in stats.iterrows()]
        lower = np.array([interval[0] for interval in intervals])
        upper = np.array([interval[1] for interval in intervals])
        axis.errorbar(stats.index, probabilities,
                      yerr=[np.maximum(0, probabilities.to_numpy() - lower),
                            np.maximum(0, upper - probabilities.to_numpy())],
                      marker="o", capsize=3, color="#2474A6")
        axis.set_title(policy)
        axis.set_xlabel("Policy intensity (0 = baseline)")
        axis.set_ylim(-0.04, 1.04)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Probability of final adoption >= 50%")
    figure.suptitle(f"{title} (95% Wilson intervals)")
    return _save_additional_figure(figure, filename)


def plot_policy_success(trajectories: pd.DataFrame) -> Path:
    runs = _final_trajectories(trajectories, "scenario")
    return _plot_policy_success(runs, "figure3a_policy_success.png",
                                "Policy success by intensity")


def plot_policy_paired_changes(trajectories: pd.DataFrame) -> Path:
    finals = _final_trajectories(trajectories, "scenario").rename(
        columns={"adoption": "final_adoption"}
    )
    baseline = finals[finals["policy"] == "Baseline"]
    policies = finals[finals["policy"] != "Baseline"]
    if baseline.empty or policies.empty:
        raise ValueError("Expected baseline and policy trajectories.")
    pairs = _paired_changes(policies, baseline, ["scenario", "policy", "intensity"])
    scenarios = pairs[["scenario", "policy", "intensity"]].drop_duplicates()
    scenarios = scenarios.sort_values(["policy", "intensity"])
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for position, scenario in enumerate(scenarios["scenario"]):
        changes = pairs[pairs["scenario"] == scenario].sort_values("seed")["change"]
        offsets = np.linspace(-0.25, 0.25, len(changes))
        axis.scatter(position + offsets, changes, s=14, alpha=0.4, color="#2474A6")
        axis.plot([position - 0.3, position + 0.3], [changes.mean()] * 2,
                  color="#D97706", linewidth=2)
    axis.axhline(0, color="#666666", linestyle="--")
    axis.set_xticks(range(len(scenarios)), scenarios["scenario"], rotation=30, ha="right")
    axis.set_ylabel("Final adoption change vs matched baseline")
    axis.set_ylim(-1.02 if pairs["change"].min() < 0 else -0.02, 1.02)
    axis.set_title("Policy effect by seed (orange = mean)")
    axis.grid(alpha=0.2)
    return _save_additional_figure(figure, "figure3b_policy_paired_changes.png")


def plot_combined_response(summary: pd.DataFrame) -> Path:
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    levels = sorted(summary["infrastructure_increment_level"].unique())
    profiles = {}
    for level in levels:
        subset = summary[summary["infrastructure_increment_level"] == level]
        subset = subset.sort_values("subsidy_level")
        profile = tuple(zip(subset["subsidy_level"], subset["success_probability"]))
        profiles.setdefault(profile, []).append(level)
    colors = plt.colormaps["viridis"](np.linspace(0.05, 0.85, len(profiles)))
    for (profile, matching_levels), color in zip(profiles.items(), colors):
        indices = [levels.index(level) for level in matching_levels]
        if len(matching_levels) > 1 and indices == list(range(indices[0], indices[-1] + 1)):
            label = f"{matching_levels[0]:g}-{matching_levels[-1]:g} ({len(matching_levels)} levels)"
        else:
            label = ", ".join(f"{level:g}" for level in matching_levels)
        subsidies, probabilities = zip(*profile)
        axis.plot(subsidies, probabilities, marker="o", markersize=3, color=color, label=label)
    axis.set(xlabel="Temporary subsidy", ylabel="Probability of final adoption >= 50%",
             ylim=(-0.04, 1.04), title="Combined policy response")
    axis.legend(title="Infrastructure addition per step\n(identical responses grouped)",
                bbox_to_anchor=(1.02, 1),
                loc="upper left", frameon=False)
    axis.grid(alpha=0.2)
    return _save_additional_figure(figure, "figure4a_combined_response.png")


def plot_combined_paired_changes(runs: pd.DataFrame) -> Path:
    subsidy = runs["subsidy_level"].min()
    infrastructure = runs["infrastructure_increment_level"].min()
    reference = runs[(runs["subsidy_level"] == subsidy)
                     & (runs["infrastructure_increment_level"] == infrastructure)]
    if reference.empty:
        raise ValueError("The weakest sampled policy combination is missing.")
    pairs = _paired_changes(
        runs, reference, ["subsidy_level", "infrastructure_increment_level"]
    )
    pairs["improved"] = pairs["change"] > 0
    grouped = pairs.groupby(["subsidy_level", "infrastructure_increment_level"])
    mean_change = grouped["change"].mean().unstack().sort_index().sort_index(axis=1)
    improved = grouped["improved"].mean().unstack().sort_index().sort_index(axis=1)
    if mean_change.isna().any().any() or improved.isna().any().any():
        raise ValueError("Combined policy grid is incomplete.")
    figure, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    for axis, grid, title, cmap, vmin, label in (
        (axes[0], mean_change, "Mean change", "RdBu", -1, "Final adoption change"),
        (axes[1], improved, "Share of seeds improved", "viridis", 0, "Share of seeds"),
    ):
        image = axis.imshow(grid.to_numpy(), origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=1)
        axis.set_xticks(range(len(grid.columns)), [f"{value:g}" for value in grid.columns])
        axis.set_yticks(range(len(grid.index)), [f"{value:g}" for value in grid.index])
        axis.set(xlabel="Infrastructure addition per step", ylabel="Temporary subsidy",
                 title=title)
        for row in range(len(grid.index)):
            for col in range(len(grid.columns)):
                value = grid.iloc[row, col]
                text = f"{value:+.2f}" if vmin < 0 else f"{value:.0%}"
                if vmin < 0:
                    color = "white" if abs(value) > 0.6 else "black"
                else:
                    color = "white" if value < 0.5 else "black"
                axis.text(col, row, text, ha="center", va="center", color=color, fontsize=8)
        figure.colorbar(image, ax=axis, label=label)
    figure.suptitle(f"Matched-seed changes vs subsidy {subsidy:g}, infrastructure {infrastructure:g}")
    return _save_additional_figure(figure, "figure4b_combined_paired_changes.png")


def plot_separate_policy_success(runs: pd.DataFrame) -> Path:
    return _plot_policy_success(runs, "figure3d_separate_success.png",
                                "Separate-policy success by intensity")


def plot_separate_transition_times(runs: pd.DataFrame) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True,
                                constrained_layout=True)
    baseline = runs[runs["policy"] == "Baseline"]
    if baseline.empty:
        plt.close(figure)
        raise ValueError("Expected an unforced baseline.")
    for axis, policy in zip(axes, ("Temporary payoff subsidy", "Infrastructure capital shock")):
        selected = pd.concat([baseline, runs[runs["policy"] == policy]])
        if not (selected["policy"] == policy).any():
            plt.close(figure)
            raise ValueError(f"No runs found for {policy}.")
        intensities = sorted(selected["intensity"].unique())
        for position, intensity in enumerate(intensities):
            group = selected[selected["intensity"] == intensity]
            successful = group[group["success"]]
            reached = successful[successful["transition_time"].notna()].sort_values("seed")
            offsets = np.linspace(-0.25, 0.25, len(reached))
            axis.scatter(position + offsets, reached["transition_time"],
                         s=16, alpha=0.5, color="#2474A6")
            axis.text(position, 0.98, f"{len(reached)}/{len(successful)}",
                      transform=axis.get_xaxis_transform(), ha="center", va="top",
                      fontsize=8)
        axis.set_xticks(range(len(intensities)), [f"{value:g}" for value in intensities])
        axis.set_xlim(-0.5, len(intensities) - 0.5)
        if not selected["success"].any():
            axis.text(0.5, 0.5, "No successful runs", transform=axis.transAxes,
                      ha="center", va="center", color="#666666")
        axis.set_xlabel("Policy intensity (0 = baseline)")
        axis.set_title(policy)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("First step with adoption >= 90%")
    figure.suptitle("Transition times among successful runs (reached 90% / successful)")
    return _save_additional_figure(figure, "figure3e_separate_transition_times.png")


def plot_network_structure(networks: dict) -> Path:
    import networkx as nx

    figure, axes = plt.subplots(1, 3, figsize=(13, 5), constrained_layout=True)
    for axis, (name, graph) in zip(axes, networks.items()):
        degrees = np.array([degree for _, degree in graph.degree()])
        if name == "Complete":
            positions = nx.circular_layout(graph)
            edge_alpha, edge_width = 0.02, 0.3
        else:
            connected = graph.subgraph([n for n, d in graph.degree() if d > 0])
            positions = nx.spring_layout(connected, seed=42, k=1.5 / np.sqrt(len(connected)))
            isolates = [n for n, d in graph.degree() if d == 0]
            for i, node in enumerate(isolates):
                angle = 2 * np.pi * i / max(len(isolates), 1)
                positions[node] = 1.15 * np.array([np.cos(angle), np.sin(angle)])
            edge_alpha, edge_width = 0.35, 0.5
        nx.draw_networkx_edges(
            graph, positions, ax=axis, alpha=edge_alpha, width=edge_width, edge_color="gray"
        )
        nodes = nx.draw_networkx_nodes(
            graph,
            positions,
            ax=axis,
            node_size=8 + 4 * degrees if name != "Complete" else 12,
            node_color=degrees,
            cmap="viridis",
            vmin=0,
            vmax=max(degrees.max(), 1),
            linewidths=0,
        )
        axis.set_title(
            f"{name}\n{graph.number_of_edges()} edges, "
            f"mean degree {degrees.mean():.1f}, max {degrees.max()}",
            fontsize=10,
        )
        axis.set_aspect("equal")
        axis.set_axis_off()
    figure.colorbar(nodes, ax=axes, shrink=0.7, label="Node degree")
    return _save_additional_figure(figure, "figure_network_structures.png")
