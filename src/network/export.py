from pathlib import Path
import pandas as pd
from network.graphs import create_comparison_networks

def export_networks_for_gephi(n: int, output_dir: Path, seed: int) -> None:
    """
    Creates and exports the comparison networks (complete, Erdős-Rényi, and Barabási-Albert)
    as node and undirected edge CSVs, suitable for import into Gephi.
    
    Arguments:
        n (int): Number of nodes in the network.
        output_dir (Path): Directory to save the exported CSV files.
        seed (int): Random seed for reproducibility.
    """
    networks = create_comparison_networks(n, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, network in networks.items():
        nodes = pd.DataFrame(
            ((node, str(node)) for node in sorted(network.nodes())),
            columns=["Id", "Label"],
        )
        edges = pd.DataFrame(
            ((source, target, "Undirected") for source, target in network.edges()),
            columns=["Source", "Target", "Type"],
        )
        nodes.to_csv(output_dir / f"{name.lower()}_nodes.csv", index=False)
        edges.to_csv(output_dir / f"{name.lower()}_edges.csv", index=False)