import networkx as nx

from network.config import (
    N,
    T,
    BASELINE_ENSEMBLE_SIZE,
    BASELINE_INITIAL_ADOPTION_GRID,
    BASELINE_INITIAL_INFRASTRUCTURE_GRID,
    PART2_ENSEMBLE_SIZE,
    PART2_INITIAL_ADOPTION,
    PART2_INITIAL_INFRASTRUCTURE,
    POLICY_ENSEMBLE_SIZE,
    POLICY_INITIAL_ADOPTION,
    POLICY_INITIAL_INFRASTRUCTURE,
    SUBSIDY_START_TIME,
    SUBSIDY_DURATION,
    SUBSIDY_LEVELS,
    INFRASTRUCTURE_SHOCK_START_TIME,
    INFRASTRUCTURE_SHOCK_LEVELS,
    POLICY_THRESHOLD_SUBSIDY_LEVELS,
    POLICY_THRESHOLD_INFRASTRUCTURE_SHOCK_LEVELS,
    RANDOM_SEED,
    RESULTS_DIR,
    CSV_DIR,
    IMG_DIR
)
from network.experiments import (
    run_baseline_system_analysis,
    run_network_structure_analysis,
    run_policy_comparison,
    run_combined_policy_threshold_analysis,
)
from network.plots import (
    plot_baseline_heatmap,
    plot_network_comparison,
    plot_policy_comparison,
    plot_combined_policy_thresholds,
)

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # part 1: baseline system analysis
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
    print(f"Completed baseline system analysis: {len(sweep)} parameter combinations.")
    print(f"Saved Figure 1 to {figure_path}")

    # part 2: network structure analysis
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
    print("Completed network structure analysis.")
    print(f"Saved Figure 2 to {network_figure}")

    # part 3: policy intervention design and evaluation
    policy_network = nx.barabasi_albert_graph(N, m=3, seed=RANDOM_SEED)
    policy_trajectories, policy_summary = run_policy_comparison(
        network=policy_network,
        t=T,
        replications=POLICY_ENSEMBLE_SIZE,
        initial_adoption=POLICY_INITIAL_ADOPTION,
        initial_infrastructure=POLICY_INITIAL_INFRASTRUCTURE,
        seed=RANDOM_SEED,
        subsidy_start_time=SUBSIDY_START_TIME,
        subsidy_duration=SUBSIDY_DURATION,
        subsidy_levels=SUBSIDY_LEVELS,
        infrastructure_shock_start_time=INFRASTRUCTURE_SHOCK_START_TIME,
        infrastructure_shock_levels=INFRASTRUCTURE_SHOCK_LEVELS,
    )
    policy_trajectories.to_csv(CSV_DIR / "policy_trajectories.csv", index=False)
    policy_summary.to_csv(CSV_DIR / "policy_summary.csv", index=False)
    policy_figure = plot_policy_comparison(policy_trajectories)
    print("Completed policy intervention analysis.")
    print(f"Saved Figure 3 to {policy_figure}")

    combined_runs, combined_summary = run_combined_policy_threshold_analysis(
        network=policy_network,
        t=T,
        replications=POLICY_ENSEMBLE_SIZE,
        initial_adoption=POLICY_INITIAL_ADOPTION,
        initial_infrastructure=POLICY_INITIAL_INFRASTRUCTURE,
        seed=RANDOM_SEED,
        subsidy_start_time=SUBSIDY_START_TIME,
        subsidy_duration=SUBSIDY_DURATION,
        subsidy_levels=POLICY_THRESHOLD_SUBSIDY_LEVELS,
        infrastructure_shock_start_time=INFRASTRUCTURE_SHOCK_START_TIME,
        infrastructure_shock_levels=POLICY_THRESHOLD_INFRASTRUCTURE_SHOCK_LEVELS,
    )
    combined_runs.to_csv(CSV_DIR / "combined_policy_runs.csv", index=False)
    combined_summary.to_csv(CSV_DIR / "combined_policy_summary.csv", index=False)
    combined_figure = plot_combined_policy_thresholds(combined_summary)
    print(f"Completed combined policy threshold analysis: {len(combined_summary)} combinations.")
    print(f"Saved Figure 4 to {combined_figure}")

if __name__ == "__main__":
    main()