# -*- coding: utf-8 -*-
import os
import glob
import random
import networkx as nx
from src.controller.rl_optimizer import train_offline
from src.topology.generators import load_graph

def generate_synthetic_datasets(num_per_type=20, min_nodes=20, max_nodes=500):
    graphs = []
    
    print(f"Generating synthetic datasets ({num_per_type} of each type)...")
    
    # 1. Barabasi-Albert (Scale-Free)
    for _ in range(num_per_type):
        n = random.randint(min_nodes, max_nodes)
        m = random.randint(1, min(5, n-1))
        try:
            G = nx.barabasi_albert_graph(n, m)
            graphs.append(G)
        except:
            pass
            
    # 2. Watts-Strogatz (Small-World)
    for _ in range(num_per_type):
        n = random.randint(min_nodes, max_nodes)
        k = random.randint(2, min(10, n-1))
        if k % 2 != 0: k += 1
        p = random.uniform(0.1, 0.5)
        try:
            G = nx.watts_strogatz_graph(n, k, p)
            graphs.append(G)
        except:
            pass
            
    # 3. Erdos-Renyi (Random)
    for _ in range(num_per_type):
        n = random.randint(min_nodes, max_nodes)
        avg_k = random.randint(4, 10)
        p = avg_k / n
        try:
            G = nx.erdos_renyi_graph(n, p)
            if nx.is_connected(G):
                graphs.append(G)
            else:
                largest_cc = max(nx.connected_components(G), key=len)
                G_sub = G.subgraph(largest_cc).copy()
                if G_sub.number_of_nodes() >= min_nodes:
                    graphs.append(G_sub)
        except:
            pass
            
    print(f"Generated {len(graphs)} synthetic graphs.")
    return graphs

def load_raw_datasets(data_dir='data/raw'):
    graphs = []
    if not os.path.exists(data_dir):
        print(f"Data directory {data_dir} not found.")
        return graphs
        
    files = glob.glob(os.path.join(data_dir, '*.gml'))
    print(f"Loading raw datasets from {data_dir} ({len(files)} files)...")
    
    for f in files:
        try:
            G = nx.read_gml(f, label='id')
            if G.is_multigraph():
                G = nx.Graph(G)
            
            if not nx.is_connected(G):
                largest_cc = max(nx.connected_components(G), key=len)
                G = G.subgraph(largest_cc).copy()
                
            if G.number_of_nodes() > 10:
                graphs.append(G)
        except Exception as e:
            pass
            
    print(f"Loaded {len(graphs)} raw graphs.")
    return graphs

def main():
    # 1. Generate Synthetic Data
    synthetic_graphs = generate_synthetic_datasets(num_per_type=50, min_nodes=20, max_nodes=500)
    
    # 2. Load Raw Data
    raw_graphs = load_raw_datasets()
    
    # 3. Combine
    all_graphs = synthetic_graphs + raw_graphs
    print(f"Total training graphs: {len(all_graphs)}")
    
    if not all_graphs:
        print("No graphs found/generated. Exiting.")
        return

    # 4. Train
    # Using 100 epochs as requested
    train_offline(all_graphs, epochs=100, save_path='models/rl_agent.pth')

if __name__ == "__main__":
    main()
