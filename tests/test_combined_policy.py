import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict
from unittest.mock import patch

import networkx as nx
import numpy as np
import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from network.experiments import run_combined_policy_threshold_analysis
from network.plots import plot_combined_policy_thresholds
from network.simulation import run_simulation


class CombinedArguments(TypedDict):
    network: nx.Graph
    t: int
    replications: int
    initial_adoption: float
    initial_infrastructure: float
    seed: int
    subsidy_start_time: int
    subsidy_duration: int
    subsidy_levels: Sequence[float] | npt.NDArray[np.float64]
    infrastructure_shock_start_time: int
    infrastructure_shock_levels: Sequence[float] | npt.NDArray[np.float64]


class CombinedPolicyTests(unittest.TestCase):
    def setUp(self):
        self.network = nx.path_graph(5)
        self.arguments: CombinedArguments = dict(
            network=self.network,
            t=4,
            replications=2,
            initial_adoption=0.4,
            initial_infrastructure=0.2,
            seed=10,
            subsidy_start_time=1,
            subsidy_duration=2,
            subsidy_levels=(0.0, 1.0),
            infrastructure_shock_start_time=2,
            infrastructure_shock_levels=(0.0, 0.5),
        )

    def test_grid_matches_direct_simulations_and_controls(self):
        runs, summary = run_combined_policy_threshold_analysis(**self.arguments)
        self.assertEqual(len(runs), 8)
        self.assertEqual(len(summary), 4)
        for row in runs.itertuples(index=False):
            adoption, infrastructure = run_simulation(
                self.network,
                t=4,
                seed=row.seed,
                initial_adoption=0.4,
                initial_infrastructure=0.2,
                payoff_subsidy=(1, 3, row.subsidy_level) if row.subsidy_level else None,
                infrastructure_shock=(2, row.infrastructure_shock_level)
                if row.infrastructure_shock_level else None,
            )
            self.assertEqual(row.seed, 10 + row.replication)
            self.assertEqual(row.final_adoption, adoption[-1])
            self.assertEqual(row.final_infrastructure, infrastructure[-1])
            self.assertEqual(row.success, adoption[-1] >= 0.5)
            self.assertEqual(row.durable_success, np.all(adoption[3:] >= 0.9))

    def test_numpy_level_grids(self):
        runs, summary = run_combined_policy_threshold_analysis(**{
            **self.arguments,
            "subsidy_levels": np.array([0.0, 1.0]),
            "infrastructure_shock_levels": np.array([0.0, 0.5]),
        })
        self.assertEqual(len(runs), 8)
        self.assertEqual(len(summary), 4)

    def test_probabilities_require_durability_after_policy_end(self):
        histories = [
            np.array([0.2, 0.9, 0.9, 0.9, 0.4]),
            np.array([0.2, 0.9, 0.9, 0.9, 1.0]),
        ]
        with patch("network.experiments.run_simulation", side_effect=[
            (history, np.zeros(5)) for history in histories
        ]):
            runs, summary = run_combined_policy_threshold_analysis(
                **{**self.arguments, "subsidy_levels": (0.0,),
                   "infrastructure_shock_levels": (0.0,)}
            )
        self.assertEqual(runs["durable_success"].tolist(), [False, True])
        self.assertEqual(summary.iloc[0]["success_probability"], 0.5)
        self.assertEqual(summary.iloc[0]["durable_transition_probability"], 0.5)
        self.assertAlmostEqual(summary.iloc[0]["std_final_adoption"], 0.3)

    def test_invalid_grid_and_timing_rejected(self):
        for override in (
            {"subsidy_levels": ()},
            {"subsidy_levels": np.array([])},
            {"subsidy_levels": (0.0, 0.0)},
            {"infrastructure_shock_levels": np.array([0.5, 0.5])},
            {"infrastructure_shock_levels": (-0.1,)},
            {"subsidy_levels": (float("nan"),)},
            {"subsidy_start_time": 4},
            {"infrastructure_shock_start_time": 4},
            {"subsidy_duration": 4},
            {"replications": 0},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                run_combined_policy_threshold_analysis(**{**self.arguments, **override})

    def test_plot_writes_grid_figure(self):
        _, summary = run_combined_policy_threshold_analysis(**self.arguments)
        with tempfile.TemporaryDirectory() as directory:
            with patch("network.plots.IMG_DIR", Path(directory)):
                figure = plot_combined_policy_thresholds(summary)
            self.assertTrue(figure.is_file())
            self.assertGreater(figure.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
