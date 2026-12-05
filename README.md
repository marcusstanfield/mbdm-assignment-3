# EV Adoption, Coordination, and Policy Intervention

This repository reproduces the experiments, figures, and
policy presentation for Assignment 3 in Model-Based Decision Making course at UvA.

# Start

```shell
pip install -r requirements.txt
python src/main.py
```

The run takes the model parameters from `src/network/config.py`.

It creates:

- Figures 1–4 in `results/img/`.
- Reproducible sweep, trajectory, summary, and graph-metadata CSVs in
  `results/csv/`.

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
  and a one-time infrastructure shock are applied at step 25; each policy is
  evaluated at three intensity levels against an unforced baseline.
- **Combined policy:** On the same graph, initial conditions, timing and matched
  seeds as Part 3, sweep subsidy levels 0–2.5 in increments of 0.5 and shock
  levels 0–1 in increments of 0.2. Zero-strength rows and columns provide
  baseline and single-policy controls. The shock increases infrastructure at
  the intervention step, capped at 1.

  `combined_policy_runs.csv` records each replication and
  `combined_policy_summary.csv` reports outcomes for each pair. Figure 4 shows
  the probabilities of final adoption of at least 50% and of **durable
  success** (adoption at least 90% at the end of the subsidy and at every
  subsequent step through the horizon). Its cells reveal the sampled regions
  where combinations work or fail; intermediate thresholds are not measured,
  and probabilities describe stochastic adopter sets on one fixed network,
  not guarantees or estimates across different graphs.
