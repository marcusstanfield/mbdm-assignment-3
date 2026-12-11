# EV Adoption, Coordination, and Policy Intervention

This repository reproduces the experiments, figures, and
policy presentation for Assignment 3 in Model-Based Decision Making course at UvA.

# Start

```shell
pip install -r requirements.txt
python src/main.py
```

The run takes the model parameters from `src/network/config.py`.
It prints the elapsed time for each experiment, including writing CSVs and
generating its figure. The policy comparison creates the BA graph; the combined
policy experiment reuses it.

It creates:

- Figures 1–4 and their supplementary plots in `results/img/`.
- Reproducible sweep, trajectory, summary, and graph-metadata CSVs in
  `results/csv/`.
- Gephi node and edge tables for each network in `results/csv/gephi/`.

To generate the supplementary figures and the Part 3 intensity plot from the
existing CSVs without rerunning simulations:

```shell
PYTHONPATH=src python -c "from main import plot_results; plot_results()"
```

The supplementary plots show final-adoption distributions and phase
trajectories (Part 2); policy success rates, matched-seed changes from the
unforced baseline, separate-policy intensity outcomes and transition times
(Part 3); combined-policy response curves and matched-seed
changes relative to the smallest sampled subsidy and infrastructure increment
(Part 4), including the share of seeds with improved final adoption.
The success curves use 95% Wilson intervals. Phase plots show individual paths
and their stepwise mean. Transition times are first crossings of 90% adoption
among runs with final adoption at least 50%; labels show how many such runs
reached 90%. The Part 4 comparison is not a synergy test. As with the original
figures, probabilities describe initial-adopter variation on fixed networks,
not uncertainty across graphs.

In Gephi's Data Laboratory, import a network's `*_nodes.csv` as a nodes table,

then its matching `*_edges.csv` as an edges table. Start a separate workspace
for each network. Edges are undirected; isolated nodes are included in the node
tables. These exports use the current `N` and `RANDOM_SEED` from the config,
and the same network construction as the comparison experiment.

The success of the simulation is defined as final adoption of EV of at least 50%. At each step, strategy choices and infrastructure are updated from the same current adoption state, as in the assignment's infrastructure equation. A capital shock is applied before that step's payoffs and infrastructure update.
Existing generated results must be regenerated after model changes.

## Experiments and seeds

- **Part 1:** Complete, ER and BA networks with 200 agents, 150 steps, a
  20 × 20 initial-state grid, and 20 replications per cell. Each cell and
  replication uses a deterministic seed derived from 42. Both baseline CSVs
  include a `topology` column. Figure 1 shows mean final adoption and the
  instantaneous threshold.
- **Part 2:** One fixed ER graph (`p=0.03`) and one fixed BA graph (`m=3`),
  both generated with graph seed 42. The complete graph is included as a
  benchmark. Each topology uses 100 replications with matched random adopter
  sets, using seeds 42–141. Initial conditions are adoption 0.25 and
  infrastructure 0.50.
- **Part 3:** A fixed BA graph generated with seed 42 and 100 matched
  replications using seeds 42–141. The subcritical initial condition is
  adoption 0.20 and infrastructure 0.25. With the current configuration, the
  temporary subsidy runs from step 24 to 72 (exclusive), and a one-time
  infrastructure shock occurs at step 12. Each policy is evaluated separately
  against an unforced baseline. Figure 3 compares the five levels defined by
  `PART3_SUBSIDY_LEVELS` and `PART3_INFRASTRUCTURE_SHOCK_LEVELS`, along with the
  unforced baseline. The same levels are used for the success, paired-effect,
  and separate-policy analyses. `policy_trajectories.csv`,
  `policy_summary.csv`, `separate_policy_runs.csv`, and
  `separate_policy_summary.csv` contain these results. Within each policy,
  levels must have distinct two-decimal labels.

  Figure 3c shows final adoption for each replication and tested intensity.
  Horizontal offsets separate overlapping points and have no numeric meaning;
  the dashed line marks 50% final adoption. The summary reports the minimum,
  quartiles, median and maximum. Durable success means adoption stays at least
  90% from the subsidy end (also used for the baseline) or, for a shock, from
  the step immediately after the shock, through the end of the simulation. These
  different reference steps are recorded in the CSVs. The plotted points are
  sampled outcomes, not exact thresholds or guarantees.
- **Combined policy:** On the same graph, initial conditions and matched seeds
  as Part 3, the current configuration sweeps subsidy levels 0.5–5 in increments
  of 0.5 and infrastructure additions of 0.05–0.5 per step in increments of
  0.05. The subsidy runs from step 24 to 72 (exclusive). Independently, the
  same infrastructure amount is added before payoffs on each step from 12 to
  132 (exclusive), with infrastructure capped at 1. Configure that window
  using `PART4_INFRASTRUCTURE_START_TIME` and `PART4_INFRASTRUCTURE_DURATION`.

  `combined_policy_runs.csv` records each replication and
  `combined_policy_summary.csv` reports outcomes for each pair. Figure 4 shows
  the probabilities of final adoption of at least 50% and of **durable
  success** (adoption at least 90% at the later end of the two intervention
  windows and at every subsequent step through the horizon). Both CSVs record
  this common reference as `policy_end`.
  Its cells reveal the sampled regions
  where combinations work or fail; intermediate thresholds are not measured,
  and probabilities describe stochastic adopter sets on one fixed network,
  not guarantees or estimates across different graphs.
