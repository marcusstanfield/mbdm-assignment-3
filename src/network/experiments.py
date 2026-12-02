import networkx as nx
import numpy as np
import pandas as pd

from network.simulation import create_network, run_simulation


def run_baseline_system_analysis(
    n: int,
    t: int,
    ensemble_size: int,
    adoption_grid_size: int,
    infrastructure_grid_size: int,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Runs a baseline sweep for initial adoption and infrastructure values. Initial adoption and infrastructure values are distributed evenly across the range [0, 1], and for every combination of these values,

    Arguments:
        n (int): The number of nodes in the complete network on which the simulation is performed.
        t (int): The number of time steps for the simulation.
        ensemble_size (int): The number of replications for each parameter combination.
        adoption_grid_size (int): The number of points in the initial adoption grid.
        infrastructure_grid_size (int): The number of points in the initial infrastructure grid.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: A tuple containing the sweep DataFrame and the ensemble DataFrame.
    """
    if n < 1:
        raise ValueError("Number of nodes must be a positive integer.")
    if t < 1:
        raise ValueError("Number of time steps must be a positive integer.")
    if ensemble_size < 1:
        raise ValueError("Ensemble size must be a positive integer.")
    if adoption_grid_size < 1:
        raise ValueError("Adoption grid size must be a positive integer.")
    if infrastructure_grid_size < 1:
        raise ValueError("Infrastructure grid size must be a positive integer.")

    adoption_grid = np.linspace(0.0, 1.0, adoption_grid_size)
    infrastructure_grid = np.linspace(0.0, 1.0, infrastructure_grid_size)
    rows: list[dict] = []
    ensemble_records: list[dict] = []
    
    network = create_network(n)
    for adoption_index, initial_adoption in enumerate(adoption_grid):
        for infrastructure_index, initial_infrastructure in enumerate(infrastructure_grid):
            final_adoptions = []
            final_infrastructures = []
            for replication in range(ensemble_size):
                _seed = seed + (
                    adoption_index * infrastructure_grid_size + infrastructure_index
                ) * ensemble_size + replication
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
    if n < 4:
        raise ValueError("Network size must be at least four.")
    if replications < 1:
        raise ValueError("Replication count must be positive.")
    if not 0.0 <= initial_adoption <= 1.0:
        raise ValueError("Initial adoption must be in range [0, 1].")
    if not 0.0 <= initial_infrastructure <= 1.0:
        raise ValueError("Initial infrastructure must be in range [0, 1].")

    networks = {
        "Complete": create_network(n),
        "ER": nx.erdos_renyi_graph(n, p=0.03, seed=seed),
        "BA": nx.barabasi_albert_graph(n, m=3, seed=seed),
    }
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
    start_time: int,
    subsidy_duration: int,
    subsidy_levels: tuple[float, ...],
    infrastructure_shock_levels: tuple[float, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if replications < 1:
        raise ValueError("Replication count must be positive.")
    if not 0 <= start_time < t:
        raise ValueError("Intervention start time must be in range [0, t).")
    if subsidy_duration < 1 or start_time + subsidy_duration > t:
        raise ValueError("Subsidy duration must fit within the simulation horizon.")
    if any(not np.isfinite(level) or level <= 0.0 for level in subsidy_levels):
        raise ValueError("Subsidy levels must be positive finite numbers.")
    if any(
        not np.isfinite(level) or level <= 0.0
        for level in infrastructure_shock_levels
    ):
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
            "payoff_subsidy": (start_time, start_time + subsidy_duration, level),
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
            "infrastructure_shock": (start_time, level),
        }
        for level in infrastructure_shock_levels
    )

    trajectory_records: list[dict] = []
    policy_end = min(start_time + subsidy_duration, t)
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
            transition_steps = np.flatnonzero(adoption >= 0.9)
            transition_time = (
                int(transition_steps[0]) if transition_steps.size else np.nan
            )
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
    summary["mean_adoption_at_policy_end"] = summary["scenario"].map(
        policy_end_adoption
    )
    return trajectories, summary
