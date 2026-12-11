# -*- coding: utf-8 -*-
"""Generate BA scale-free (Barabási–Albert) test networks into data/testdata/.

Usage:
    python scripts/generate_ba_networks.py
"""
import networkx as nx
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / 'data' / 'testdata'
SIZES = [50, 100, 200, 500]
M = 3  # edges each new node connects


def generate_ba_network(n, m=M):
    """Build a BA scale-free network with n nodes; edge weight defaults to 1.0."""
    print(f'Generating BA network: N={n}, m={m} ...')
    G = nx.barabasi_albert_graph(n, m)
    for u, v in G.edges():
        G[u][v]['weight'] = 1.0
    return G


def save_gml(G, filename):
    try:
        nx.write_gml(G, str(filename))
        print(f'Saved: {filename}')
    except Exception as e:
        print(f'Failed to save {filename}: {e}')


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for n in SIZES:
        G = generate_ba_network(n)
        save_gml(G, OUTPUT_DIR / f'BA_{n}.gml')


if __name__ == '__main__':
    main()
