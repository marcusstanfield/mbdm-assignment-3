import networkx as nx
import pandas as pd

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
    return i + INFRASTRUCTURE_ADJUSTMENT_RATE * (x - i)

def run_simulation(
    network: nx.Graph,
    t: int = 150,
    seed: int = 42):
    """_summary_

    Args:
        t (int, optional): _description_. Defaults to 150.
        seed (int, optional): _description_. Defaults to 42.
    """
    pass