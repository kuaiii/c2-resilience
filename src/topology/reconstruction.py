# -*- coding: utf-8 -*-
import networkx as nx
import random
from math import ceil

def calculate_formula(d):
    numerator = 2 * d ** 2 * (d - 1) * (d - 1)
    denominator = 2 * d - 1
    result = (numerator / denominator) ** (1 / 3)
    return result

def construct_Two(G, controllers_rate):
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if n < 2 or controllers_rate <= 0:
        # Nothing to reconstruct for a trivial graph or a zero controller rate
        return G.copy()
    total_degree = 2 * m
    k = ceil(n * controllers_rate)
    
    if k == 0: k = 1
    if k >= n: k = n - 1  # at least one low-degree node
    
    avg_deg = total_degree / n
    A = calculate_formula(avg_deg)
    kmax = int(A * (1 / controllers_rate) ** (2/3))
    
    # BOUND kmax
    kmax = min(kmax, n - 1)
    kmax = max(kmax, 1)
    
    # Compute remaining degree for low-degree nodes
    remaining = total_degree - k * kmax
    n_low = n - k
    
    if n_low <= 0:
        # Degenerate case: all nodes are hubs
        degree_seq = [kmax] * n
    else:
        # Distribute remaining degrees as evenly as possible, >=1
        min_low_sum = n_low  # each at least degree 1
        if remaining < min_low_sum:
            # Reduce kmax to make it feasible
            kmax = (total_degree - min_low_sum) // k
            kmax = max(1, kmax)
            remaining = total_degree - k * kmax
        
        base = remaining // n_low
        extra = remaining % n_low
        low_degrees = [base + 1] * extra + [base] * (n_low - extra)
        low_degrees = [max(1, d) for d in low_degrees]
        degree_seq = [kmax] * k + low_degrees
    
    # Ensure even sum
    if sum(degree_seq) % 2 == 1:
        degree_seq[0] += 1
    
    # Generate graph
    try:
        G_multi = nx.configuration_model(degree_seq, seed=42)
        G_simple = nx.Graph(G_multi)  # removes parallel edges
        G_simple.remove_edges_from(nx.selfloop_edges(G_simple))
        return G_simple
    except:
        return nx.expected_degree_graph(degree_seq, selfloops=False)