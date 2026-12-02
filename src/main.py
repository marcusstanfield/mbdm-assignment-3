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
    POLICY_INFRASTRUCTURE_SHOCK_LEVELS,
    POLICY_INITIAL_ADOPTION,
    POLICY_INITIAL_INFRASTRUCTURE,
    POLICY_START_TIME,
    POLICY_SUBSIDY_DURATION,
    POLICY_SUBSIDY_LEVELS,
    RANDOM_SEED,
    RESULTS_DIR,
    CSV_DIR,
    IMG_DIR
)
from network.experiments import (
    run_baseline_system_analysis,
    run_network_structure_analysis,
    run_policy_comparison,
)
from network.plots import (
    plot_baseline_heatmap,
    plot_network_comparison,
    plot_policy_comparison,
)

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # part 1: baseline system analysis
    # sweep, ensemble = run_baseline_system_analysis(
    #     n=N,
    #     t=T,
    #     ensemble_size=BASELINE_ENSEMBLE_SIZE,
    #     adoption_grid_size=BASELINE_INITIAL_ADOPTION_GRID,
    #     infrastructure_grid_size=BASELINE_INITIAL_INFRASTRUCTURE_GRID,
    #     seed=RANDOM_SEED
    # )
    # sweep.to_csv(CSV_DIR / "baseline_sweep.csv", index=False)
    # ensemble.to_csv(CSV_DIR / "baseline_ensemble.csv", index=False)
    # figure_path = plot_baseline_heatmap(sweep)
    # print(f"Completed baseline system analysis: {len(sweep)} parameter combinations.")
    # print(f"Saved Figure 1 to {figure_path}")
    # print("Saved Part 1 CSV tables under results/csv/")

    # part 2: network structure analysis
    network_trajectories, network_summary, network_metadata = (
        run_network_structure_analysis(
            n=N,
            t=T,
            replications=PART2_ENSEMBLE_SIZE,
            initial_adoption=PART2_INITIAL_ADOPTION,
            initial_infrastructure=PART2_INITIAL_INFRASTRUCTURE,
            seed=RANDOM_SEED,
        )
    )
    network_trajectories.to_csv(CSV_DIR / "network_trajectories.csv", index=False)
    network_summary.to_csv(CSV_DIR / "network_summary.csv", index=False)
    network_metadata.to_csv(CSV_DIR / "network_metadata.csv", index=False)
    network_figure = plot_network_comparison(network_trajectories)
    print(f"Saved Figure 2 to {network_figure}")

    return
    # part 3: policy intervention design and evaluation
    policy_trajectories, policy_summary = run_policy_comparison(
        network=nx.barabasi_albert_graph(N, m=3, seed=RANDOM_SEED),
        t=T,
        replications=POLICY_ENSEMBLE_SIZE,
        initial_adoption=POLICY_INITIAL_ADOPTION,
        initial_infrastructure=POLICY_INITIAL_INFRASTRUCTURE,
        seed=RANDOM_SEED,
        start_time=POLICY_START_TIME,
        subsidy_duration=POLICY_SUBSIDY_DURATION,
        subsidy_levels=POLICY_SUBSIDY_LEVELS,
        infrastructure_shock_levels=POLICY_INFRASTRUCTURE_SHOCK_LEVELS,
    )
    policy_trajectories.to_csv(CSV_DIR / "policy_trajectories.csv", index=False)
    policy_summary.to_csv(CSV_DIR / "policy_summary.csv", index=False)
    policy_figure = plot_policy_comparison(policy_trajectories)
    print(f"Saved Figure 3 to {policy_figure}")

if __name__ == "__main__":
    main()