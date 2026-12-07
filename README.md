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

- Figures 1–5 in `results/img/` (Part 1 is currently disabled in `main.py`).
- Reproducible sweep, trajectory, summary, and graph-metadata CSVs in
  `results/csv/`.
- Gephi node and edge tables for each network in `results/csv/gephi/`.

To export the networks without running the experiments:

```shell
python src/export_networks.py
```

In Gephi's Data Laboratory, import a network's `*_nodes.csv` as a nodes table,
then its matching `*_edges.csv` as an edges table. Start a separate workspace
for each network. Edges are undirected; isolated nodes are included in the node
tables. These exports use the current `N` and `RANDOM_SEED` from the config,
and the same network construction as the comparison experiment.

The success of the simulation is defined as final adoption of EV of at least 50%. At each step, strategy choices and infrastructure are updated from the same current adoption state, as in the assignment's infrastructure equation. A capital shock is applied before that step's payoffs and infrastructure update.
Existing generated results must be regenerated after model changes.

## Experiments and seeds

- **Part 1:** Complete network, 200 agents, 150 steps, a 20 × 20 initial-state
  grid, and 20 replications per cell. Each cell and replication uses a
  deterministic seed derived from 42. Both baseline CSVs include a `topology`
  column. Figure 1 shows mean final adoption and the instantaneous threshold.
  The ER and BA sweeps are temporarily disabled; restore them by switching to
  the commented `networks` and `topologies` assignments in
  `src/network/experiments.py` and `src/network/plots.py`, respectively.
- **Part 2:** One fixed ER graph (`p=0.03`) and one fixed BA graph (`m=3`),
  both generated with graph seed 7. The complete graph is included as a
  benchmark. Each topology uses 100 replications with matched random adopter
  sets, using seeds 20000–20099. Initial conditions are adoption 0.25 and
  infrastructure 0.50.
- **Part 3:** A fixed BA graph generated with seed 42 and 100 matched
  replications using seeds 42–141. The subcritical initial condition is
  adoption 0.20 and infrastructure 0.25. A temporary payoff subsidy (15 steps)
  starts at step 10, and a one-time infrastructure shock occurs at step 50;
  each policy is evaluated at three intensity levels against an unforced baseline.
- **Combined policy:** On the same graph, initial conditions and matched seeds
  as Part 3, sweep subsidy levels 0.5–5 in increments of 0.5 and infrastructure
  additions of 0.1–1 per step in increments of 0.1. The subsidy runs from step
  10 to 25 (exclusive). Independently, the same infrastructure amount is added
  before payoffs on each step from 50 to 65 (exclusive), with infrastructure
  capped at 1. Configure that window using `COMBINED_INFRASTRUCTURE_START_TIME`
  and `COMBINED_INFRASTRUCTURE_DURATION`.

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
- **Separate-policy thresholds:** Using the same BA graph, initial conditions,
  intervention timing and matched seeds as Part 3, sweep one policy at a time
  over the configured Part 4 numeric ranges, plus an unforced baseline. The
  infrastructure policy here remains a one-time shock, not repeated additions.
  The runs and
  summaries are saved as `separate_policy_runs.csv` and
  `separate_policy_summary.csv`; Figure 5 shows each replication's final
  adoption at each tested intensity. Horizontal offsets separate overlapping
  points and have no numeric meaning. The dashed line marks 50% final adoption;
  the summary reports the minimum, quartiles, median and maximum rather than
  success probabilities. Success means final adoption of at least 50%. Durable success
  means adoption stays at least 90% from the subsidy end (also used for the
  baseline) or, for the shock, from the step immediately after the shock,
  through the end of the simulation. These different reference steps are
  recorded in the CSVs. The plotted points are sampled outcomes, not exact
  thresholds or guarantees.
