from time import perf_counter

import networkx as nx
import pandas as pd

from network.config import (
    N,
    T,
    RANDOM_SEED,
    RESULTS_DIR,
    CSV_DIR,
    IMG_DIR,
    
    BASELINE_ENSEMBLE_SIZE,
    BASELINE_INITIAL_ADOPTION_GRID,
    BASELINE_INITIAL_INFRASTRUCTURE_GRID,
    PART2_ENSEMBLE_SIZE,
    PART2_INITIAL_ADOPTION,
    PART2_INITIAL_INFRASTRUCTURE,
    PART3_ENSEMBLE_SIZE,
    PART3_INITIAL_ADOPTION,
    PART3_INITIAL_INFRASTRUCTURE,
    PART3_SUBSIDY_START_TIME,
    PART3_SUBSIDY_DURATION,
    PART3_SUBSIDY_LEVELS,
    PART3_INFRASTRUCTURE_SHOCK_START_TIME,
    PART3_INFRASTRUCTURE_SHOCK_LEVELS,
    PART4_ENSEMBLE_SIZE,
    PART4_INITIAL_ADOPTION,
    PART4_INITIAL_INFRASTRUCTURE,
    PART4_SUBSIDY_START_TIME,
    PART4_SUBSIDY_DURATION,
    PART4_SUBSIDY_LEVELS,
    PART4_INFRASTRUCTURE_SHOCK_LEVELS,
    PART4_INFRASTRUCTURE_START_TIME,
    PART4_INFRASTRUCTURE_DURATION,
)
from network.graphs import create_comparison_networks
from network.export import export_networks_for_gephi
from network.experiments import (
    run_baseline_system_analysis,
    run_network_structure_analysis,
    run_policy_comparison,
    run_combined_policy_threshold_analysis,
    summarize_separate_policy_trajectories,
)
from network.plots import (
    plot_baseline_heatmap,
    plot_network_comparison,
    plot_policy_comparison,
    plot_combined_policy_thresholds,
    plot_separate_policy_thresholds,
    plot_network_distributions,
    plot_network_structure,
    plot_network_phase,
    plot_policy_success,
    plot_policy_paired_changes,
    plot_combined_response,
    plot_combined_paired_changes,
    plot_separate_policy_success,
    plot_separate_transition_times,
)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    export_networks_for_gephi(
        n=N,
        output_dir=CSV_DIR / "gephi",
        seed=RANDOM_SEED
    )
    print(f"Saved Gephi network tables to {CSV_DIR / 'gephi'}")
    plot_network_structure(create_comparison_networks(N, RANDOM_SEED))

    # part 1: baseline system analysis
    start = perf_counter()
    sweep, ensemble = run_baseline_system_analysis(
        n=N,
        t=T,
        replications=BASELINE_ENSEMBLE_SIZE,
        adoption_grid_size=BASELINE_INITIAL_ADOPTION_GRID,
        infrastructure_grid_size=BASELINE_INITIAL_INFRASTRUCTURE_GRID,
        seed=RANDOM_SEED
    )
    sweep.to_csv(CSV_DIR / "baseline_sweep.csv", index=False)
    ensemble.to_csv(CSV_DIR / "baseline_ensemble.csv", index=False)
    figure_path = plot_baseline_heatmap(sweep)
    print(f"Completed baseline system analysis: {len(sweep)} parameter combinations "
          f"in {perf_counter() - start:.2f} seconds.")
    print(f"Saved Figure 1 to {figure_path}")

    # part 2: network structure analysis
    start = perf_counter()
    network_trajectories, network_summary, network_metadata = run_network_structure_analysis(
        n=N,
        t=T,
        replications=PART2_ENSEMBLE_SIZE,
        initial_adoption=PART2_INITIAL_ADOPTION,
        initial_infrastructure=PART2_INITIAL_INFRASTRUCTURE,
        seed=RANDOM_SEED,
    )
    network_trajectories.to_csv(CSV_DIR / "network_trajectories.csv", index=False)
    network_summary.to_csv(CSV_DIR / "network_summary.csv", index=False)
    network_metadata.to_csv(CSV_DIR / "network_metadata.csv", index=False)
    network_figure = plot_network_comparison(network_trajectories)
    plot_network_distributions(network_trajectories)
    plot_network_phase(network_trajectories)
    print(f"Completed network structure analysis in {perf_counter() - start:.2f} seconds.")
    print(f"Saved Figure 2 to {network_figure}")

    # part 3: policy intervention design and evaluation
    policy_network = nx.barabasi_albert_graph(N, m=3, seed=RANDOM_SEED)
    start = perf_counter()
    policy_trajectories, policy_summary = run_policy_comparison(
        network=policy_network,
        t=T,
        replications=PART3_ENSEMBLE_SIZE,
        initial_adoption=PART3_INITIAL_ADOPTION,
        initial_infrastructure=PART3_INITIAL_INFRASTRUCTURE,
        seed=RANDOM_SEED,
        subsidy_start_time=PART3_SUBSIDY_START_TIME,
        subsidy_duration=PART3_SUBSIDY_DURATION,
        subsidy_levels=PART3_SUBSIDY_LEVELS,
        infrastructure_shock_start_time=PART3_INFRASTRUCTURE_SHOCK_START_TIME,
        infrastructure_shock_levels=PART3_INFRASTRUCTURE_SHOCK_LEVELS,
    )
    separate_runs, separate_summary = summarize_separate_policy_trajectories(
        policy_trajectories, T, PART3_SUBSIDY_START_TIME, PART3_SUBSIDY_DURATION,
        PART3_INFRASTRUCTURE_SHOCK_START_TIME,
    )
    policy_trajectories.to_csv(CSV_DIR / "policy_trajectories.csv", index=False)
    policy_summary.to_csv(CSV_DIR / "policy_summary.csv", index=False)
    separate_runs.to_csv(CSV_DIR / "separate_policy_runs.csv", index=False)
    separate_summary.to_csv(CSV_DIR / "separate_policy_summary.csv", index=False)
    comparison_scenarios = (
        {"Unforced baseline"}
        | {f"Subsidy +{level:.2f}" for level in PART3_SUBSIDY_LEVELS}
        | {f"Infrastructure shock +{level:.2f}" for level in PART3_INFRASTRUCTURE_SHOCK_LEVELS}
    )
    comparison_trajectories = policy_trajectories[
        policy_trajectories["scenario"].isin(comparison_scenarios)
    ]
    policy_figure = plot_policy_comparison(comparison_trajectories)
    plot_policy_success(policy_trajectories)
    plot_policy_paired_changes(policy_trajectories)
    plot_separate_policy_thresholds(separate_runs)
    plot_separate_policy_success(separate_runs)
    plot_separate_transition_times(separate_runs)
    print(f"Completed policy intervention analysis: {len(separate_summary)} scenarios "
            f"in {perf_counter() - start:.2f} seconds.")
    print(f"Saved Figure 3 to {policy_figure}")

    # part 4: combined policy threshold analysis
    start = perf_counter()
    combined_runs, combined_summary = run_combined_policy_threshold_analysis(
        network=policy_network,
        t=T,
        replications=PART4_ENSEMBLE_SIZE,
        initial_adoption=PART4_INITIAL_ADOPTION,
        initial_infrastructure=PART4_INITIAL_INFRASTRUCTURE,
        seed=RANDOM_SEED,
        subsidy_start_time=PART4_SUBSIDY_START_TIME,
        subsidy_duration=PART4_SUBSIDY_DURATION,
        subsidy_levels=PART4_SUBSIDY_LEVELS,
        infrastructure_start_time=PART4_INFRASTRUCTURE_START_TIME,
        infrastructure_duration=PART4_INFRASTRUCTURE_DURATION,
        infrastructure_increment_levels=PART4_INFRASTRUCTURE_SHOCK_LEVELS,
    )
    combined_runs.to_csv(CSV_DIR / "combined_policy_runs.csv", index=False)
    combined_summary.to_csv(CSV_DIR / "combined_policy_summary.csv", index=False)
    combined_figure = plot_combined_policy_thresholds(combined_summary)
    plot_combined_response(combined_summary)
    plot_combined_paired_changes(combined_runs)
    print(f"Completed combined policy threshold analysis: {len(combined_summary)} combinations "
          f"in {perf_counter() - start:.2f} seconds.")
    print(f"Saved Figure 4 to {combined_figure}")

if __name__ == "__main__":
    main()