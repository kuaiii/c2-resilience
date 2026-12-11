# -*- coding: utf-8 -*-
"""Single-run experiment entry point.

Usage (runs from any directory; the script switches to the project root first):
    python main.py --dataset GtsCe --attack random --batch_size 5
    python main.py --synthetic --nodes 100 --attack target --batch_size 5
"""
import argparse
import networkx as nx
import os
import sys
from pathlib import Path
from tqdm import tqdm

# All input/output paths are relative to the project root, so switch there first
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.topology.generators import load_graph, construct_random, construct_ba
from src.topology.reconstruction import construct_Two
from src.topology.optimization import construct_Three, construct_onion
from src.controller.manager import ControllerManager
from src.utils.io import save_x_values_to_csv, save_statistics_to_csv
from src.visualization.result_plotter import plot_curve

def print_topology_info(name, G):
    """
    Print detailed topology information including degree distribution stats.
    """
    if G is None:
        print(f"\n--- {name} : None ---")
        return
        
    degrees = sorted((d for _, d in G.degree()), reverse=True)
    
    print(f"\n--- {name} Topology Info ---")
    print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    
    if len(degrees) > 0:
        avg_degree = sum(degrees) / len(degrees)
        print(f"Degree Stats: Max={max(degrees)}, Min={min(degrees)}, Avg={avg_degree:.4f}")
        
        # Print degree sequence (condensed if too long)
        if len(degrees) <= 50:
            print(f"Degree Sequence: {degrees}")
        else:
            print(f"Degree Sequence (Top 20): {degrees[:20]} ...")
            print(f"Degree Sequence (Bottom 20): {degrees[-20:]}")
            # print(f"Full Degree Sequence: {degrees}") # Uncomment if full dump is needed

def main():
    parser = argparse.ArgumentParser(description='SDN Topology Resilience Simulation')
    parser.add_argument('--dataset', type=str, default='GtsCe', help='Dataset name (e.g., GtsCe, Chinanet)')
    parser.add_argument('--synthetic', action='store_true', help='Use synthetic BA network')
    parser.add_argument('--nodes', type=int, default=100, help='Number of nodes for synthetic network')
    parser.add_argument('--rate', type=float, default=0.1, help='Controller placement rate')
    parser.add_argument('--batch_size', type=int, default=1, help='Number of simulation runs')
    parser.add_argument('--attack', type=str, default='random', choices=['hybrid', 'random', 'target'], help='Attack mode')
    
    args = parser.parse_args()
    
    dataset_name = args.dataset
    is_synthetic = args.synthetic
    scale = args.nodes
    cover_rate = args.rate
    batch_size = args.batch_size
    current_attack_mode = args.attack
    
    print(f"\nProcessing Topology: {dataset_name}...")
    
    G = None
    if is_synthetic:
        try:
            print(f"Generating BA Scale-Free Network (N={scale}, m=3)...")
            G = nx.barabasi_albert_graph(scale, 3)
            for u, v in G.edges():
                G[u][v]['weight'] = 1.0
            dataset_name = f"BA_{scale}"
        except Exception as e:
            print(f"Failed to generate synthetic network: {e}")
            return
    else:
        gml_path = os.path.join('data', 'testdata', f'{dataset_name}.gml')
        if not os.path.exists(gml_path):
            # Try looking in raw if not found in testdata
            gml_path = os.path.join('data', 'raw', f'{dataset_name}.gml')
             
        G, pos = load_graph(gml_path)
    
    if G is None or G.number_of_nodes() == 0:
        print(f"Skipping {dataset_name}: Load/Generate failed or empty graph.")
        return
        
    edge_num = G.number_of_edges()
    node_num = G.number_of_nodes()
    
    print(f"Nodes: {node_num}, Edges: {edge_num}")
    
    x_values = {
        "Baseline": [],
        "RCP": [],
        "随机部署": [],
        "混合指标": [],
        "双层构造": []
    }
    
    r_values = {
        "Baseline": [],
        "RCP": [],
        "随机部署": [],
        "混合指标": [],
        "双层构造": []
    }
    
    # Determine Experiment ID
    base_dir = os.path.join('results', 'pictures', dataset_name, 'control', current_attack_mode)
    experiment_id = 1
    if os.path.exists(base_dir):
        subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
        numeric_subdirs = []
        for d in subdirs:
            try:
                numeric_subdirs.append(int(d))
            except ValueError:
                pass
        if numeric_subdirs:
            experiment_id = max(numeric_subdirs) + 1
    
    print(f"Experiment ID: {experiment_id}")
    
    plot_flag = not is_synthetic
    
    print(f"Starting {batch_size} simulations...")
    for ijk in tqdm(range(batch_size), desc=f"Simulating {dataset_name}"):
        # Generate comparative topologies
        G1 = construct_random(node_num, edge_num)
        G2 = construct_ba(node_num, edge_num) # New: BA scale-free reconstruction
        G3 = construct_Two(G, cover_rate)
        G4 = construct_Three(G, cover_rate)
        G5 = construct_onion(G, max_iter=2000) # New: ONION optimization
        
        # Organize topologies into a dictionary
        all_G = {
            "G": G,   # Original
            "G1": G1, # Random
            "G2": G2, # Scale-free
            "G3": G3, # Bimodal
            "G4": G4, # GA Optimized
            "G5": G5  # ONION Optimized
        }
        
        # Print Topology Info for the first iteration
        if ijk == 0:
            print_topology_info("Original (Baseline/RCP)", G)
            print_topology_info("Random (G1 - 随机部署)", G1)
            print_topology_info("Scale-Free (G2)", G2)
            print_topology_info("Bimodal (G3 - 双层构造/RL-RCP)", G3)
            print_topology_info("GA Optimized (G4 - 混合指标)", G4)
            print_topology_info("ONION Optimized (G5 - ONION)", G5)
        
        manager = ControllerManager(all_G, cover_rate, node_num, dataset_name, experiment_id)
        x_values = manager.run_simulation(current_attack_mode, x_values, r_values, ijk, plot_flag)
    
    save_x_values_to_csv(x_values, f"{dataset_name}_{current_attack_mode}")
    save_x_values_to_csv(r_values, f"{dataset_name}_{current_attack_mode}", filename="r_values_results.csv")
    
    stats_save_dir = os.path.join('results', 'pictures', dataset_name, 'control', current_attack_mode, str(experiment_id))
    save_statistics_to_csv(x_values, stats_save_dir)
    save_statistics_to_csv(r_values, stats_save_dir, filename="r_statistics.csv")
    
    if not is_synthetic:
        try:
            plot_curve(x_values, dataset_name, current_attack_mode, experiment_id)
        except Exception as e:
            print(f"Plotting failed: {e}")
            
    print("Task completed.")

if __name__ == "__main__":
    main()
