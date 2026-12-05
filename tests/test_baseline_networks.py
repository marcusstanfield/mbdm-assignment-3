import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import matplotlib.figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from network.experiments import run_baseline_system_analysis
from network.plots import plot_baseline_heatmap
from network.simulation import create_network, run_simulation


class BaselineNetworkTests(unittest.TestCase):
    def test_sweep_runs_only_complete_network(self):
        with patch("network.experiments._create_comparison_networks",
                   side_effect=AssertionError("Unexpected multi-network sweep")):
            sweep, ensemble = run_baseline_system_analysis(
                n=8, t=4, replications=2, adoption_grid_size=3,
                infrastructure_grid_size=2, seed=42,
            )
        self.assertEqual(len(sweep), 3 * 2)
        self.assertEqual(len(ensemble), 3 * 2 * 2)
        self.assertEqual(set(sweep["topology"]), {"Complete"})
        self.assertEqual(set(ensemble["topology"]), {"Complete"})
        for row in ensemble.itertuples(index=False):
            adoption, infrastructure = run_simulation(
                create_network(8), t=4, seed=row.seed,
                initial_adoption=row.initial_adoption,
                initial_infrastructure=row.initial_infrastructure,
            )
            self.assertEqual(row.final_adoption, adoption[-1])
            self.assertEqual(row.final_infrastructure, infrastructure[-1])

    def test_plot_has_one_complete_network_panel(self):
        sweep, _ = run_baseline_system_analysis(
            n=8, t=2, replications=1, adoption_grid_size=2,
            infrastructure_grid_size=2, seed=42,
        )
        saved = {}
        original_savefig = matplotlib.figure.Figure.savefig

        def capture_figure(figure, *args, **kwargs):
            saved["axes"] = figure.axes[:]
            return original_savefig(figure, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            with patch("network.plots.IMG_DIR", Path(directory)), patch.object(
                matplotlib.figure.Figure, "savefig", capture_figure
            ):
                path = plot_baseline_heatmap(sweep)
            self.assertTrue(path.is_file())
            self.assertEqual(len(saved["axes"]), 2)  # plot and colorbar
            axis = saved["axes"][0]
            self.assertEqual(axis.get_title(), "Complete")
            self.assertEqual(len(axis.lines), 1)
            grid = sweep.pivot(index="initial_adoption", columns="initial_infrastructure",
                               values="mean_final_adoption")
            np.testing.assert_array_equal(axis.images[0].get_array(), grid.to_numpy())
            self.assertEqual(axis.images[0].get_clim(), (0.0, 1.0))

    def test_small_network_and_incomplete_plot_are_rejected(self):
        with self.assertRaises(ValueError):
            run_baseline_system_analysis(3, 2, 1, 2, 2)
        sweep, _ = run_baseline_system_analysis(8, 2, 1, 2, 2)
        with self.assertRaises(ValueError):
            plot_baseline_heatmap(sweep.assign(topology="ER"))
        with self.assertRaises(ValueError):
            plot_baseline_heatmap(sweep.iloc[1:])


if __name__ == "__main__":
    unittest.main()
