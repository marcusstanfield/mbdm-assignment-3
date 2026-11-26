from network.config import (
    N, T
)
from network.simulation import create_network

def main():
    network = create_network(N)
    print(network)

if __name__ == "__main__":
    main()