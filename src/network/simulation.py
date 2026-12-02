import networkx as nx
import numpy as np

from network.config import (
    BASELINE_COORDINATION_PAYOFF,
    INFRASTRUCTURE_FEEDBACK_SENSITIVITY,
    INFRASTRUCTURE_ADJUSTMENT_RATE
)
from network.seeding import (
    choose_seed_set
)


def create_network(n: int) -> nx.Graph:
    """
    Creates the complete (fully connected) network of `n` nodes.

    Parameters:
        n (int): Number of nodes of the desired network. All pairs of distinct nodes have an edge that connects them.

    Returns:
        nx.Graph: Fully connected network.
    """
    return nx.complete_graph(n, create_using=None)

def calculate_coordination_payoff(i: float) -> float:
    """
    Calculates coordination payoff for adopting an EV, based on the fixed baseline coordination payoff,
    infrastructure feedback sensitivity and current global level of charging infrastructure.

    Parameters:
        i (float): Current global level of the charging infrastructure.

    Returns:
        float: New value of the coordination payoff.
    """
    if not 0.0 <= i <= 1.0:
        raise ValueError("Current global level of charging infrastructure must be in range [0, 1].")
    return BASELINE_COORDINATION_PAYOFF + INFRASTRUCTURE_FEEDBACK_SENSITIVITY * i

def calculate_charging_infrastructure(i: float, x: float) -> float:
    """
    Calculates new value of the global charging infrastructure level.

    Parameters:
        i (float): Current global level of charging infrastructure.
        x (float): Current aggregate fraction of EV adopters in the population.

    Returns:
        float: New value of the global charging infrastructure level.
    """
    if not 0.0 <= i <= 1.0:
        raise ValueError("Current global level of charging infrastructure must be in range [0, 1].")
    if not 0.0 <= x <= 1.0:
        raise ValueError("Aggregate fraction of EV adopters in the population must be in range [0, 1].")
    updated = i + INFRASTRUCTURE_ADJUSTMENT_RATE * (x - i)
    return float(np.clip(updated, 0.0, 1.0))


def _simulate_step_for_fully_connected_network(
    n: int,
    adopters: np.ndarray,
    coordination_payoff: float
) -> np.ndarray:
    next_adopters = np.empty_like(adopters)
    ev_count = int(adopters.sum())
    if ev_count == 0:
        next_adopters[:] = False
    elif ev_count == n:
        ev_candidate_payoff = coordination_payoff
        next_adopters[:] = ev_candidate_payoff >= 1.0
    else:
        ev_candidate_payoff = ((ev_count - 1) / (n - 1)) * coordination_payoff
        if ev_candidate_payoff > 1.0:
            next_adopters[:] = True
        elif ev_candidate_payoff < 1.0:
            next_adopters[:] = False
        else:
            next_adopters[:] = adopters
            
    return next_adopters


def _simulate_step(
    network: nx.Graph,
    nodes: np.ndarray,
    node_to_index: dict[int, int],
    adopters: np.ndarray,
    coordination_payoff: float
) -> np.ndarray:
    n = len(nodes)
    candidate_payoffs = np.full(n, 1.0, dtype=float)
    next_adopters = np.empty_like(adopters)
    for candidate, node in enumerate(nodes):
        if adopters[candidate]:
            degree = network.degree(node)
            if degree:
                ev_neighbours = sum(
                    bool(adopters[node_to_index[int(other)]])
                    for other in network.neighbors(node)
                )
                candidate_payoffs[candidate] = (ev_neighbours / degree) * coordination_payoff
            else:
                candidate_payoffs[candidate] = 0.0

    for node in nodes:
        i = node_to_index[int(node)]
        neighbours = [
            node_to_index[int(neighbour)]
            for neighbour in network.neighbors(node)
        ]

        # Candidate iteration order is the agent itself followed by
        # neighbours. The strict update is used for unequal payoffs;
        # exact ties retain the first/highest candidate in this order.
        candidates = [i] + neighbours
        best_candidate = candidates[0]
        for candidate in candidates[1:]:
            if candidate_payoffs[candidate] > candidate_payoffs[best_candidate]:
                best_candidate = candidate
        next_adopters[i] = adopters[best_candidate]
    
    return next_adopters

def run_simulation(
    network: nx.Graph,
    t: int = 150,
    seed: int = 42,
    initial_adoption: float = 0.0,
    initial_infrastructure: float = 0.0,
    payoff_subsidy: tuple[int, int, float] | None = None,
    infrastructure_shock: tuple[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Main simulation loop for the EV adoption simulation.

    Returns two arrays containing the adoption fraction and infrastructure level
    at time 0 through time ``t``. The final adoption fraction is therefore at
    index ``t``. Infrastructure and strategies are updated from the same
    current-step state. An infrastructure shock is reflected in the history
    at the step when it is applied.
    """
    if network.number_of_nodes() == 0:
        raise ValueError("Network must contain at least one node.")
    if t <= 0:
        raise ValueError("Time horizon must be a positive integer.")
    if not 0.0 <= initial_adoption <= 1.0:
        raise ValueError("Initial adoption fraction must be in range [0, 1].")
    if not 0.0 <= initial_infrastructure <= 1.0:
        raise ValueError("Initial infrastructure must be in range [0, 1].")
    if payoff_subsidy is not None:
        start, end, amount = payoff_subsidy
        if not 0 <= start < end <= t:
            raise ValueError("Payoff subsidy must satisfy 0 <= start < end <= t.")
        if not np.isfinite(amount) or amount <= 0.0:
            raise ValueError("Payoff subsidy amount must be a positive finite number.")
    if infrastructure_shock is not None:
        shock_time, amount = infrastructure_shock
        if not 0 <= shock_time < t:
            raise ValueError("Infrastructure shock time must be in range [0, t).")
        if not np.isfinite(amount) or amount <= 0.0:
            raise ValueError(
                "Infrastructure shock amount must be a positive finite number."
            )

    # choose initial adopters
    rng = np.random.default_rng(seed)
    nodes = np.asarray(sorted(network.nodes()), dtype=int)
    n = len(nodes)
    seed_count = int(round(initial_adoption * n))
    adopters = np.zeros(n, dtype=bool)
    adopter_nodes = rng.choice(n, size=seed_count, replace=False)
    adopters[adopter_nodes] = True

    infrastructure = float(initial_infrastructure)
    adoption_history = np.empty(t + 1, dtype=float)
    infrastructure_history = np.empty(t + 1, dtype=float)
    adoption_history[0] = float(adopters.mean())
    infrastructure_history[0] = infrastructure

    node_to_index = {node: index for index, node in enumerate(nodes)}
    is_fully_connected = network.number_of_edges() == n * (n - 1) // 2
    for step in range(t):
        if infrastructure_shock is not None and step == infrastructure_shock[0]:
            infrastructure = min(1.0, infrastructure + infrastructure_shock[1])
            infrastructure_history[step] = infrastructure

        coordination_payoff = calculate_coordination_payoff(infrastructure)
        if payoff_subsidy is not None and payoff_subsidy[0] <= step < payoff_subsidy[1]:
            coordination_payoff += payoff_subsidy[2]
        
        if is_fully_connected:
            next_adopters = _simulate_step_for_fully_connected_network(
                n=n,
                adopters=adopters,
                coordination_payoff=coordination_payoff
            )
        else:
            next_adopters = _simulate_step(
                network=network,
                nodes=nodes,
                node_to_index=node_to_index,
                adopters=adopters,
                coordination_payoff=coordination_payoff
            )
        infrastructure = calculate_charging_infrastructure(
            infrastructure,
            float(adopters.mean()),
        )
        adopters = next_adopters
        adoption_history[step + 1] = float(adopters.mean())
        infrastructure_history[step + 1] = infrastructure

    return adoption_history, infrastructure_history