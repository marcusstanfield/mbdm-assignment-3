# NOTE: for now, this module is not used. I left it for the future possible inclusion of other seeding strategies in the analysis.


from typing import Literal

import networkx as nx
import numpy as np
from network.config import RANDOM_SEED

SeedStrategy = Literal["random", "degree", "betweenness"]
RandomSeedDistribution = Literal["homogeneous", "uniform", "truncated-normal", "normal"]


def calculate_seed_scores(
    graph: nx.Graph,
    strategy: SeedStrategy,
) -> dict | None:
    """
    Calculates node scores for a seeding strategy.

    Parameters:
        graph (networkx.Graph):
            Network whose nodes are candidates for the initial seed set.
        strategy ({"random", "degree", "betweenness"}):
            Seeding strategy. Random seeding does not require node scores.

    Returns:
        dict or None: 
            Mapping from node to degree or normalized betweenness score, or
            ``None`` for random seeding.

    Raises:
        ValueError: If ``strategy`` is not supported.
    """
    if strategy == "degree":
        return dict(graph.degree())
    if strategy == "betweenness":
        return nx.betweenness_centrality(graph, normalized=True)
    if strategy == "random":
        return None
    raise ValueError(f"Unknown seeding strategy: {strategy}")


def distribute_random_seeds(
    size: int,
    n: int,
    distribution: RandomSeedDistribution,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Distribute distinct node indices according to a seed distribution.

    Parameters:
        size (int):
            Number of distinct seed indices to return.
        n (int):
            Number of nodes represented by indices in ``[0, n)``.
        distribution ({"homogeneous", "uniform", "truncated-normal"}):
            Spatial distribution used for the seed indices.
        rng (numpy.random.Generator or None, optional):
            Random number generator. A new default generator is created if omitted.

    Returns:
        numpy.ndarray:
            Integer node indices in ``[0, n)``.

    Raises:
        ValueError:
            If the distribution name or distribution parameters are invalid.
    """
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError("Seed size must be a non-negative integer.")
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("Network size must be a non-negative integer.")
    if size > n:
        raise ValueError("Seed size cannot exceed the network size.")
    rng = np.random.default_rng(RANDOM_SEED) if rng is None else rng

    if size == 0:
        return np.empty(0, dtype=int)

    if distribution == "homogeneous":
        indices = np.rint(np.linspace(0, n - 1, size)).astype(int)
    elif distribution == "uniform":
        indices = rng.choice(n, size=size, replace=False)
    elif distribution in ("truncated-normal", "normal"):
        mean = (n - 1) / 2
        std = n / 6
        indices_list: list[int] = []
        while len(indices_list) < size:
            needed = size - len(indices_list)
            candidates = rng.normal(mean, std, size=max(needed * 2, size))
            candidates = candidates[(candidates >= 0) & (candidates < n)]
            for candidate in candidates:
                index = int(np.floor(candidate))
                if index not in indices_list:
                    indices_list.append(index)
                    if len(indices_list) == size:
                        break
        indices = np.asarray(indices_list, dtype=int)
    else:
        raise ValueError(f"Unknown random seed distribution strategy: {distribution}")
    return indices
    

def choose_seed_set(
    graph: nx.Graph,
    strategy: SeedStrategy,
    distribution: RandomSeedDistribution | None,
    seed_fraction: float,
    rng: np.random.Generator,
    scores: dict | None = None,
) -> set:
    """
    Selects the initial adopters using a random or centrality-based strategy.
    The seed count is the nearest integer to ``seed_fraction * N``. Ties at
    the centrality cutoff are resolved at random using ``rng``.

    Parameters:
        graph (networkx.Graph):
            Network from which to select seeds.
        strategy ({"random", "degree", "betweenness"}):
            Rule used to rank or sample candidate seed nodes.
        seed_fraction (float):
            Desired fraction of network nodes to seed, between zero and one.
        rng (numpy.random.Generator):
            Random number generator used for sampling and tie resolution.
        scores (dict or None, optional):
            Precomputed node scores for degree or betweenness seeding. If omitted,
            required scores are calculated from ``graph``.

    Returns:
        set:
            Selected seed nodes.

    Raises
        ValueError:
            If the seed fraction or strategy is invalid, or centrality scores are
            unavailable for a centrality strategy.
    """
    if not 0.0 <= seed_fraction <= 1.0:
        raise ValueError("Seed fraction must be in range [0, 1].")

    nodes = list(graph)
    n = len(nodes)
    size = round(seed_fraction * n)
    if size == 0:
        return set()
    if strategy == "random":
        if distribution is None:
            raise ValueError("Random seed distribution type is required for random seeding.")
        indices = distribute_random_seeds(size, n, distribution, rng)
        return {nodes[int(index)] for index in indices}

    score = scores if scores is not None else calculate_seed_scores(graph, strategy)
    if score is None:
        raise ValueError(f"Centrality scores are required for {strategy} seeding.")

    ordered = sorted(nodes, key=lambda node: (-float(score[node]), str(node)))
    cutoff = float(score[ordered[size - 1]])
    tied = [node for node in ordered if float(score[node]) == cutoff]
    boundary = [node for node in ordered if float(score[node]) > cutoff]
    open_slots = size - len(boundary)
    tied_indices = rng.permutation(len(tied))[:open_slots]
    return set(boundary).union(tied[int(index)] for index in tied_indices)
