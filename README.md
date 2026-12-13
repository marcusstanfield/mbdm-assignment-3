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
