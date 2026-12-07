from collections.abc import Sequence
from pathlib import Path

import networkx as nx
import numpy as np
import numpy.typing as npt
import pandas as pd

from network.simulation import create_network, run_simulation


def _create_comparison_networks(n: int, seed: int) -> dict[str, nx.Graph]:
    return {
        "Complete": create_network(n),
        "ER": nx.erdos_renyi_graph(n, p=0.03, seed=seed),
        "BA": nx.barabasi_albert_graph(n, m=3, seed=seed),
    }


def export_networks_for_gephi(n: int, output_dir: Path, seed: int,) -> None:
    """Export the comparison networks as Gephi node and undirected edge CSVs."""
    if n < 4:
        raise ValueError("Network size must be at least four.")
    networks = _create_comparison_networks(n, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, network in networks.items():
        nodes = pd.DataFrame(
            ((node, str(node)) for node in sorted(network.nodes())),
            columns=["Id", "Label"],
        )
        edges = pd.DataFrame(
            ((source, target, "Undirected") for source, target in network.edges()),
            columns=["Source", "Target", "Type"],
        )
        nodes.to_csv(output_dir / f"{name.lower()}_nodes.csv", index=False)
        edges.to_csv(output_dir / f"{name.lower()}_edges.csv", index=False)


def run_baseline_system_analysis(
    n: int,
    t: int,
    replications: int,
    adoption_grid_size: int,
    infrastructure_grid_size: int,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sweep initial adoption and infrastructure over the complete network.
    Each grid cell and replication uses a deterministic seed.

    Arguments:
        n (int): Number of nodes in each network (at least four).
        t (int): The number of time steps for the simulation.
        replications (int): The number of replications for each parameter combination.
        adoption_grid_size (int): The number of points in the initial adoption grid.
        infrastructure_grid_size (int): The number of points in the initial infrastructure grid.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Per-topology summary and per-run
            results, both identified by the ``topology`` column.
    """
    if n < 4:
        raise ValueError("Network size must be at least four.")
    if t < 1:
        raise ValueError("Number of time steps must be a positive integer.")
    if replications < 1:
        raise ValueError("Number of replications must be a positive integer.")
    if adoption_grid_size < 1:
        raise ValueError("Adoption grid size must be a positive integer.")
    if infrastructure_grid_size < 1:
        raise ValueError("Infrastructure grid size must be a positive integer.")

    adoption_grid = np.linspace(0.0, 1.0, adoption_grid_size)
    infrastructure_grid = np.linspace(0.0, 1.0, infrastructure_grid_size)
    rows: list[dict] = []
    ensemble_records: list[dict] = []
    
    # workaround for now, cause for all 3 network types it takes a lot of time
    networks = _create_comparison_networks(n, seed)
    # networks = {"Complete": create_network(n)}
    for network_name, network in networks.items():
        for adoption_index, initial_adoption in enumerate(adoption_grid):
            for infrastructure_index, initial_infrastructure in enumerate(infrastructure_grid):
                final_adoptions = []
                final_infrastructures = []
                for replication in range(replications):
                    # calculate deterministic seed for each replication
                    _seed = seed + (
                        adoption_index * infrastructure_grid_size + infrastructure_index
                    ) * replications + replication
                    adoption_history, infrastructure_history = run_simulation(
                        network=network,
                        t=t,
                        seed=_seed,
                        initial_adoption=float(initial_adoption),
                        initial_infrastructure=float(initial_infrastructure),
                    )
                    final_adoption = float(adoption_history[-1])
                    final_infrastructure = float(infrastructure_history[-1])
                    final_adoptions.append(final_adoption)
                    final_infrastructures.append(final_infrastructure)
                    ensemble_records.append(
                        {
                            "topology": network_name,
                            "initial_adoption": float(initial_adoption),
                            "initial_infrastructure": float(initial_infrastructure),
                            "replication": replication,
                            "seed": _seed,
                            "final_adoption": final_adoption,
                            "final_infrastructure": float(infrastructure_history[-1]),
                        }
                    )
                rows.append(
                    {
                        "topology": network_name,
                        "initial_adoption": float(initial_adoption),
                        "initial_infrastructure": float(initial_infrastructure),
                        "mean_final_adoption": float(np.mean(final_adoptions)),
                        "std_final_adoption": float(np.std(final_adoptions)),
                        "mean_final_infrastructure": float(np.mean(final_infrastructures)),
                        "std_final_infrastructure": float(np.std(final_infrastructures)),
                    }
                )
    sweep = pd.DataFrame(rows)
    ensemble = pd.DataFrame(ensemble_records)

    return sweep, ensemble


def _settling_time(history: np.ndarray, tolerance: float = 0.01) -> int:
    """Return the first step after which adoption stays near its final value."""
    outside_band = np.flatnonzero(np.abs(history - history[-1]) > tolerance)
    if outside_band.size == 0:
        return 0
    return int(outside_band[-1] + 1)


def _summarize_runs(
    trajectories: pd.DataFrame,
    keys: list[str],
) -> pd.DataFrame:
    records: list[dict] = []
    for key_values, group in trajectories.groupby(keys, sort=False):
        if not isinstance(key_values, tuple):
            key_values = (key_values,)
        record = dict(zip(keys, key_values))
        finals = group.sort_values("step").groupby("replication")["adoption"].last()
        settling = (
            group[group["success"]]
            .groupby("replication")["settling_time"]
            .first()
        )
        record.update(
            {
                "replications": int(len(finals)),
                "success_probability": float(group.groupby("replication")["success"].first().mean()),
                "mean_final_adoption": float(finals.mean()),
                "std_final_adoption": float(finals.std(ddof=0)),
                "median_settling_time_successful": (
                    float(settling.median()) if not settling.empty else np.nan
                ),
            }
        )
        records.append(record)
    return pd.DataFrame(records)


def run_network_structure_analysis(
    n: int,
    t: int,
    replications: int,
    initial_adoption: float,
    initial_infrastructure: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run network structure analysis.

    Arguments:
        n (int): Number of nodes in the network.
        t (int): Number of time steps for the simulation.
        replications (int): Number of independent replications to run.
        initial_adoption (float): Initial fraction of adopted nodes.
        initial_infrastructure (float): Initial fraction of infrastructure nodes.
        seed (int): Random seed for reproducibility.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: A tuple containing three DataFrames:
            - Trajectories of the simulations.
            - Summarized runs.
            - Metadata of the networks.
    """
    if n < 4:
        raise ValueError("Network size must be at least four.")
    if replications < 1:
        raise ValueError("Replication count must be positive.")
    if not 0.0 <= initial_adoption <= 1.0:
        raise ValueError("Initial adoption must be in range [0, 1].")
    if not 0.0 <= initial_infrastructure <= 1.0:
        raise ValueError("Initial infrastructure must be in range [0, 1].")

    networks = _create_comparison_networks(n, seed)
    trajectory_records: list[dict] = []
    metadata_records: list[dict] = []
    for name, network in networks.items():
        degrees = np.asarray([degree for _, degree in network.degree()], dtype=float)
        metadata_records.append(
            {
                "topology": name,
                "nodes": n,
                "edges": network.number_of_edges(),
                "mean_degree": float(degrees.mean()),
                "degree_std": float(degrees.std()),
                "mean_clustering": float(nx.average_clustering(network)),
                "largest_component_share": max(map(len, nx.connected_components(network))) / n
            }
        )
        for replication in range(replications):
            _seed = seed + replication
            adoption, infrastructure = run_simulation(
                network=network,
                t=t,
                seed=_seed,
                initial_adoption=initial_adoption,
                initial_infrastructure=initial_infrastructure,
            )
            settling_time = _settling_time(adoption)
            success = bool(adoption[-1] >= 0.5)
            trajectory_records.extend(
                {
                    "topology": name,
                    "replication": replication,
                    "seed": _seed,
                    "step": step,
                    "adoption": float(adoption[step]),
                    "infrastructure": float(infrastructure[step]),
                    "success": success,
                    "settling_time": settling_time,
                }
                for step in range(t + 1)
            )
    trajectories = pd.DataFrame(trajectory_records)
    summary = _summarize_runs(trajectories, ["topology"])
    network_metadata = pd.DataFrame(metadata_records)
    return trajectories, summary, network_metadata


def run_policy_comparison(
    network: nx.Graph,
    t: int,
    replications: int,
    initial_adoption: float,
    initial_infrastructure: float,
    seed: int,
    subsidy_start_time: int,
    subsidy_duration: int,
    subsidy_levels: tuple[float, ...],
    infrastructure_shock_start_time: int,
    infrastructure_shock_levels: tuple[float, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare an unforced baseline, temporary payoff subsidies, and one-time
    infrastructure shocks on the same network. Each scenario uses the same
    replication seeds, ``seed + replication``, to match initial adopter sets.

    The subsidy applies during steps ``[subsidy_start_time, subsidy_start_time +
    subsidy_duration)``; the infrastructure shock occurs at ``infrastructure_shock_start_time``.
    All scenarios use ``policy_end = subsidy_start_time + subsidy_duration`` as the
    common reference point for measuring durability.

    Per-run outcome measures:
        success: Final adoption at step ``t`` is at least 0.5.
        settling_time: First step from which adoption remains within 0.01 of
            its final value through step ``t``.
        transition_time: First step with adoption at least 0.9, or NaN if
            adoption never reaches 0.9. A transition need not persist.
        adoption_at_policy_end: Adoption at the common reference step.
        durable_success: Adoption is at least 0.9 at ``policy_end`` and every
            subsequent step through ``t``. This includes the baseline and
            shock scenarios, although they have no subsidy to end.

    Scenario cost proxies are subsidy intensity multiplied by its duration,
    shock intensity, or zero for the baseline. These are not monetary costs
    and are not directly comparable between policy mechanisms.

    Arguments:
        network (nx.Graph): The network on which to run the policy comparison simulation.
        t (int): The total number of time steps for the simulation.
        replications (int): The number of independent simulation replications to run.
        initial_adoption (float): The initial fraction of adopted nodes in the network.
        initial_infrastructure (float): The initial level of infrastructure in the network.
        seed (int): Base random seed for reproducible, matched replications.
        subsidy_start_time (int): The time step at which the subsidy starts.
        subsidy_duration (int): The duration of the subsidy.
        subsidy_levels (tuple[float, ...]): The levels of the subsidy to test.
        infrastructure_shock_start_time (int): The time step at which the infrastructure shock occurs.
        infrastructure_shock_levels (tuple[float, ...]): The levels of the infrastructure shock to test.
        subsidy_start_time (int): The time step at which the subsidy starts.
        subsidy_duration (int): Number of subsidy steps; also determines the
            common reference step for post-policy durability.
        subsidy_levels (tuple[float, ...]): The different levels of subsidy to be tested.
        infrastructure_shock_start_time (int): The time step at which the infrastructure shock occurs.
        infrastructure_shock_levels (tuple[float, ...]): The different levels of infrastructure shock to be tested.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The trajectory and summary tables.
            The trajectory table has one row per scenario, replication, and
            step, with run-level outcomes repeated across that run's rows.
            The summary table has one row per scenario, including mean and
            population standard deviation of final adoption, probabilities of
            success, ever reaching 0.9, and durable success, mean adoption at
            the reference step, median settling time among successful runs,
            and median first transition time among runs that reached 0.9.
            Medians are NaN when no qualifying run exists.
    """
    if replications < 1:
        raise ValueError("Replication count must be positive.")
    if not 0 <= subsidy_start_time < t:
        raise ValueError("Subsidy start time must be in range [0, t).")
    if subsidy_duration < 1 or subsidy_start_time + subsidy_duration > t:
        raise ValueError("Subsidy duration must fit within the simulation horizon.")
    if any(not np.isfinite(level) or level <= 0.0 for level in subsidy_levels):
        raise ValueError("Subsidy levels must be positive finite numbers.")
    if not 0 <= infrastructure_shock_start_time < t:
        raise ValueError("Infrastructure shock start time must be in range [0, t).")
    if any(not np.isfinite(level) or level <= 0.0 for level in infrastructure_shock_levels):
        raise ValueError("Infrastructure shock levels must be positive finite numbers.")

    scenarios: list[dict] = [
        {
            "scenario": "Unforced baseline",
            "policy": "Baseline",
            "intensity": 0.0,
            "cost_proxy": 0.0,
            "payoff_subsidy": None,
            "infrastructure_shock": None,
        }
    ]
    scenarios.extend(
        {
            "scenario": f"Subsidy +{level:.2f}",
            "policy": "Temporary payoff subsidy",
            "intensity": level,
            "cost_proxy": level * subsidy_duration,
            "payoff_subsidy": (subsidy_start_time, subsidy_start_time + subsidy_duration, level),
            "infrastructure_shock": None,
        }
        for level in subsidy_levels
    )
    scenarios.extend(
        {
            "scenario": f"Infrastructure shock +{level:.2f}",
            "policy": "Infrastructure capital shock",
            "intensity": level,
            "cost_proxy": level,
            "payoff_subsidy": None,
            "infrastructure_shock": (infrastructure_shock_start_time, level),
        }
        for level in infrastructure_shock_levels
    )

    trajectory_records: list[dict] = []
    policy_end = min(subsidy_start_time + subsidy_duration, t)
    for scenario in scenarios:
        for replication in range(replications):
            _seed = seed + replication
            adoption, infrastructure = run_simulation(
                network=network,
                t=t,
                seed=_seed,
                initial_adoption=initial_adoption,
                initial_infrastructure=initial_infrastructure,
                payoff_subsidy=scenario["payoff_subsidy"],
                infrastructure_shock=scenario["infrastructure_shock"],
            )
            settling_time = _settling_time(adoption)
            success = bool(adoption[-1] >= 0.5)
            
            # apart from success when the final adoption reaches at least 50%, calculate
            # whether the adoption ever reached 90%, the time it took to do so and if it stayed
            # this way after the last step (durable success)
            transition_steps = np.flatnonzero(adoption >= 0.9)
            transition_time = int(transition_steps[0]) if transition_steps.size else np.nan
            adoption_at_policy_end = float(adoption[policy_end])
            durable_success = bool(
                adoption_at_policy_end >= 0.9
                and np.all(adoption[policy_end:] >= 0.9)
            )
            trajectory_records.extend(
                {
                    "scenario": scenario["scenario"],
                    "policy": scenario["policy"],
                    "intensity": scenario["intensity"],
                    "cost_proxy": scenario["cost_proxy"],
                    "replication": replication,
                    "seed": _seed,
                    "step": step,
                    "adoption": float(adoption[step]),
                    "infrastructure": float(infrastructure[step]),
                    "success": success,
                    "settling_time": settling_time,
                    "transition_time": transition_time,
                    "adoption_at_policy_end": adoption_at_policy_end,
                    "durable_success": durable_success,
                }
                for step in range(t + 1)
            )
    trajectories = pd.DataFrame(trajectory_records)
    summary = _summarize_runs(trajectories, ["scenario", "policy", "intensity", "cost_proxy"])
    median_transitions = (
        trajectories[trajectories["transition_time"].notna()]
        .groupby("scenario")["transition_time"]
        .median()
    )
    summary["median_transition_time"] = summary["scenario"].map(median_transitions)
    transition_probabilities = (
        trajectories.groupby(["scenario", "replication"])["transition_time"]
        .first()
        .notna()
        .groupby("scenario")
        .mean()
    )
    summary["transition_probability"] = summary["scenario"].map(transition_probabilities)
    per_run = (
        trajectories.groupby(["scenario", "replication"], sort=False)
        .first()
        .reset_index()
    )
    durability = per_run.groupby("scenario")["durable_success"].mean()
    policy_end_adoption = per_run.groupby("scenario")["adoption_at_policy_end"].mean()
    summary["durable_transition_probability"] = summary["scenario"].map(durability)
    summary["mean_adoption_at_policy_end"] = summary["scenario"].map(policy_end_adoption)
    return trajectories, summary


def run_separate_policy_threshold_analysis(
    network: nx.Graph,
    t: int,
    replications: int,
    initial_adoption: float,
    initial_infrastructure: float,
    seed: int,
    subsidy_start_time: int,
    subsidy_duration: int,
    subsidy_levels: Sequence[float] | npt.NDArray[np.float64],
    infrastructure_shock_start_time: int,
    infrastructure_shock_levels: Sequence[float] | npt.NDArray[np.float64],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sweep policies individually with an unforced, matched-seed baseline.

    The runs table retains each replication's final adoption; the summary
    describes its distribution for each scenario. Durable adoption in the runs
    table is measured from the subsidy end for subsidy and baseline runs, and
    from the step after the shock for shock runs.
    """
    for levels in (subsidy_levels, infrastructure_shock_levels):
        labels = [f"{level:.2f}" for level in levels]
        if not labels or len(set(labels)) != len(labels):
            raise ValueError("Policy levels must be nonempty and distinct to two decimal places.")

    trajectories, _ = run_policy_comparison(
        network=network,
        t=t,
        replications=replications,
        initial_adoption=initial_adoption,
        initial_infrastructure=initial_infrastructure,
        seed=seed,
        subsidy_start_time=subsidy_start_time,
        subsidy_duration=subsidy_duration,
        subsidy_levels=tuple(subsidy_levels),
        infrastructure_shock_start_time=infrastructure_shock_start_time,
        infrastructure_shock_levels=tuple(infrastructure_shock_levels),
    )
    reference_steps = {
        "Baseline": subsidy_start_time + subsidy_duration,
        "Temporary payoff subsidy": subsidy_start_time + subsidy_duration,
        "Infrastructure capital shock": infrastructure_shock_start_time + 1,
    }
    trajectories["reference_step"] = trajectories["policy"].map(reference_steps)
    reference = trajectories[trajectories["step"] == trajectories["reference_step"]]
    minimum = (
        trajectories[trajectories["step"] >= trajectories["reference_step"]]
        .groupby(["scenario", "replication"])["adoption"]
        .min()
        .rename("minimum_adoption_after_reference")
    )
    runs = (
        trajectories[trajectories["step"] == t]
        .drop(columns=["step", "adoption_at_policy_end", "durable_success"])
        .merge(
            reference[["scenario", "replication", "adoption"]].rename(
                columns={"adoption": "adoption_at_reference"}
            ),
            on=["scenario", "replication"],
            validate="one_to_one",
        )
        .merge(minimum, on=["scenario", "replication"], validate="one_to_one")
        .rename(columns={"adoption": "final_adoption", "infrastructure": "final_infrastructure"})
    )
    runs["durable_success"] = runs["minimum_adoption_after_reference"] >= 0.9
    summary = (
        runs.groupby(
            ["scenario", "policy", "intensity", "cost_proxy", "reference_step"],
            sort=False,
            as_index=False,
        )
        .agg(
            replications=("final_adoption", "size"),
            mean_final_adoption=("final_adoption", "mean"),
            std_final_adoption=("final_adoption", lambda values: values.std(ddof=0)),
            min_final_adoption=("final_adoption", "min"),
            q25_final_adoption=("final_adoption", lambda values: values.quantile(0.25)),
            median_final_adoption=("final_adoption", "median"),
            q75_final_adoption=("final_adoption", lambda values: values.quantile(0.75)),
            max_final_adoption=("final_adoption", "max"),
        )
    )
    return runs, summary


def run_combined_policy_threshold_analysis(
    network: nx.Graph,
    t: int,
    replications: int,
    initial_adoption: float,
    initial_infrastructure: float,
    seed: int,
    subsidy_start_time: int,
    subsidy_duration: int,
    subsidy_levels: Sequence[float] | npt.NDArray[np.float64],
    infrastructure_start_time: int,
    infrastructure_duration: int,
    infrastructure_increment_levels: Sequence[float] | npt.NDArray[np.float64],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sweep a subsidy and repeated infrastructure additions together.

    Seeds are matched across the grid. Success means final adoption >= 0.5;
    durable success means adoption stays >= 0.9 from the end of both policy
    windows through t. Zero intensity disables that policy.
    The returned tables contain one row per run and one per grid cell.
    """
    if replications < 1:
        raise ValueError("Replication count must be positive.")
    if not 0 <= subsidy_start_time < t:
        raise ValueError("Intervention start time must be in range [0, t).")
    if subsidy_duration < 1 or subsidy_start_time + subsidy_duration > t:
        raise ValueError("Subsidy duration must fit within the simulation horizon.")
    if not 0 <= infrastructure_start_time < t:
        raise ValueError("Infrastructure start time must be in range [0, t).")
    if infrastructure_duration < 1 or infrastructure_start_time + infrastructure_duration > t:
        raise ValueError("Infrastructure duration must fit within the simulation horizon.")
    for levels in (subsidy_levels, infrastructure_increment_levels):
        if len(levels) == 0 or any(not np.isfinite(level) or level < 0 for level in levels):
            raise ValueError("Policy levels must be nonempty and nonnegative finite numbers.")
        if len(set(levels)) != len(levels):
            raise ValueError("Policy levels must not contain duplicates.")

    records: list[dict] = []
    subsidy_end = subsidy_start_time + subsidy_duration
    infrastructure_end = infrastructure_start_time + infrastructure_duration
    policy_end = max(subsidy_end, infrastructure_end)
    for subsidy in subsidy_levels:
        for increment in infrastructure_increment_levels:
            for replication in range(replications):
                run_seed = seed + replication
                adoption, infrastructure = run_simulation(
                    network=network,
                    t=t,
                    seed=run_seed,
                    initial_adoption=initial_adoption,
                    initial_infrastructure=initial_infrastructure,
                    payoff_subsidy=(
                        (subsidy_start_time, subsidy_end, subsidy) if subsidy > 0 else None
                    ),
                    infrastructure_injection=(
                        (infrastructure_start_time, infrastructure_end, increment)
                        if increment > 0 else None
                    ),
                )
                records.append(
                    {
                        "subsidy_level": subsidy,
                        "infrastructure_increment_level": increment,
                        "policy_end": policy_end,
                        "replication": replication,
                        "seed": run_seed,
                        "final_adoption": float(adoption[-1]),
                        "final_infrastructure": float(infrastructure[-1]),
                        "adoption_at_policy_end": float(adoption[policy_end]),
                        "success": bool(adoption[-1] >= 0.5),
                        "durable_success": bool(np.all(adoption[policy_end:] >= 0.9)),
                    }
                )

    runs = pd.DataFrame(records)
    summary = (
        runs.groupby(["subsidy_level", "infrastructure_increment_level", "policy_end"], as_index=False)
        .agg(
            replications=("replication", "size"),
            success_probability=("success", "mean"),
            durable_transition_probability=("durable_success", "mean"),
            mean_final_adoption=("final_adoption", "mean"),
            std_final_adoption=("final_adoption", lambda values: values.std(ddof=0)),
            mean_adoption_at_policy_end=("adoption_at_policy_end", "mean"),
        )
    )
    return runs, summary
