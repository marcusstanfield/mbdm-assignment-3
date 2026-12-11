import networkx as nx

def create_comparison_networks(n: int, seed: int) -> dict[str, nx.Graph]:
    return {
        "Complete": nx.complete_graph(n, create_using=None),
        "ER": nx.erdos_renyi_graph(n, p=0.03, seed=seed),
        "BA": nx.barabasi_albert_graph(n, m=3, seed=seed),
    }