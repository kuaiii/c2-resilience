# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
import networkx as nx
import numpy as np
import random
import os
from math import ceil
from tqdm import tqdm

# Import K-Median helper from strategies (we will need to move it or import carefully to avoid circular deps)
# To avoid circular imports, I will re-implement a localized k_median_vectorized or similar here.

def k_median_vectorized_subset(G, points, num_to_select, pre_selected, is_weight=0):
    """
    Selects num_to_select ADDITIONAL nodes from points to minimize distance,
    given that pre_selected nodes are already centers.
    """
    if num_to_select <= 0:
        return []
        
    nodes_list = list(G.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes_list)}
    num_nodes = len(nodes_list)
    
    points_list = list(points)
    # Remove pre_selected from candidates if they are in points
    points_list = [p for p in points_list if p not in pre_selected]
    num_candidates = len(points_list)
    
    if num_candidates == 0:
        return []
        
    dist_matrix = np.full((num_candidates, num_nodes), np.inf)
    
    # Pre-calculate distances for candidates
    for i, candidate in enumerate(points_list):
        if is_weight:
            dists = nx.single_source_dijkstra_path_length(G, candidate, weight='weight')
        else:
            dists = nx.single_source_shortest_path_length(G, candidate)
        
        for target_node, d in dists.items():
            if target_node in node_to_idx:
                dist_matrix[i, node_to_idx[target_node]] = d
                
    # Initialize current minimum distances based on pre-selected nodes
    current_min_dists = np.full(num_nodes, np.inf)
    
    if pre_selected:
        for center in pre_selected:
            if is_weight:
                dists = nx.single_source_dijkstra_path_length(G, center, weight='weight')
            else:
                dists = nx.single_source_shortest_path_length(G, center)
            
            for target_node, d in dists.items():
                if target_node in node_to_idx:
                    idx = node_to_idx[target_node]
                    if d < current_min_dists[idx]:
                        current_min_dists[idx] = d
    
    selected_indices = []
    remaining_indices = set(range(num_candidates))
    
    for _ in range(num_to_select):
        if not remaining_indices:
            break

        rem_indices_list = list(remaining_indices)
        candidate_dists = dist_matrix[rem_indices_list] 
        new_dists = np.minimum(candidate_dists, current_min_dists)
        total_dists = np.sum(new_dists, axis=1)
        
        min_idx_in_rem = np.argmin(total_dists)
        best_candidate_idx = rem_indices_list[min_idx_in_rem]
        
        selected_indices.append(best_candidate_idx)
        remaining_indices.remove(best_candidate_idx)
        current_min_dists = np.minimum(current_min_dists, dist_matrix[best_candidate_idx])
        
    return [points_list[i] for i in selected_indices]


# Context-Free RL Policy (MLP)
class MLPPolicy(torch.nn.Module):
    def __init__(self, num_features, hidden_dim, output_dim):
        super(MLPPolicy, self).__init__()
        # Input: Node Features (Degree, Clustering, Betweenness)
        # Deeper Network: 4 Hidden Layers
        self.fc1 = torch.nn.Linear(num_features, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.actor = torch.nn.Linear(hidden_dim, 1) # Output score for each node

    def forward(self, x, mask=None):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        
        # Get score for each node
        scores = self.actor(x).squeeze(-1)
        
        # Mask out already selected nodes or invalid nodes if necessary
        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)
            
        # Softmax to get probability distribution for selection
        probs = F.softmax(scores, dim=0)
        return probs

def get_node_features(G):
    """
    Extract node features.
    Features: Degree (normalized), Betweenness (approx), Clustering Coeff.
    """
    num_nodes = G.number_of_nodes()
    if num_nodes == 0:
        return torch.zeros((0, 3)), []
        
    # 1. Degree Centrality
    deg = nx.degree_centrality(G)
    
    # 2. Clustering Coefficient
    clust = nx.clustering(G)
    
    # 3. Betweenness (Approximation for speed)
    bet = nx.betweenness_centrality(G, k=min(50, num_nodes))
    
    features = []
    nodes = list(G.nodes())
    for node in nodes:
        features.append([deg[node], clust[node], bet[node]])
        
    return torch.tensor(features, dtype=torch.float), nodes

def calculate_reward(G, centers):
    """
    Reward = Size of GCC after Targeted Attack (removing top degree nodes).
    """
    G_copy = G.copy()
    
    # Simulate Targeted Attack: Remove top 10% degree nodes
    num_remove = max(1, int(G.number_of_nodes() * 0.1))
    
    degrees = dict(G_copy.degree())
    targets = sorted(degrees, key=degrees.get, reverse=True)[:num_remove]
    
    for node in targets:
        if node in G_copy:
            G_copy.remove_node(node)
            
    remaining_centers = [c for c in centers if c in G_copy]
    if not remaining_centers:
        return 0.0
        
    if G_copy.number_of_nodes() == 0:
        return 0.0
        
    largest_cc = max(nx.connected_components(G_copy), key=len)
    reward = len(largest_cc) / G.number_of_nodes()
    
    return reward

_global_model = None

def load_or_train_model(model_path='models/rl_agent.pth'):
    global _global_model
    if _global_model is None:
        # Update hidden_dim to 64 to match training
        _global_model = MLPPolicy(num_features=3, hidden_dim=64, output_dim=1)
        if os.path.exists(model_path):
            try:
                _global_model.load_state_dict(torch.load(model_path))
                print(f"Loaded pre-trained model from {model_path}")
            except Exception as e:
                print(f"Failed to load model: {e}. Using initialized model.")
        else:
            print(f"No pre-trained model found at {model_path}. Using initialized model.")
            
    return _global_model

def predict(G, k, model=None):
    if model is None:
        model = load_or_train_model()
        
    model.eval()
    
    x, node_list = get_node_features(G)
    if len(node_list) == 0:
        return []
        
    selected_indices = []
    mask = torch.zeros(len(node_list), dtype=torch.bool)
    
    with torch.no_grad():
        for _ in range(k):
            probs = model(x, mask)
            action = torch.argmax(probs)
            
            selected_indices.append(action.item())
            mask[action.item()] = True
            
    best_centers = [node_list[i] for i in selected_indices]
    return best_centers

def train_and_select(G, k, episodes=50):
    # This function is now REPLACED by the hybrid community-aware logic
    # But we keep it as a fallback or entry point if G is connected and small.
    # However, for the "RL-RCP" logic requested by user, we need a new function.
    
    # Check if we should use the hybrid approach (Community -> RL -> K-Median)
    if os.path.exists('models/rl_agent.pth'):
        # Hybrid Approach Implementation
        return hybrid_rl_select(G, k)
    else:
        # Fallback for online training (using old single graph logic, updated for consistency)
        return train_offline_single(G, k, episodes)

def hybrid_rl_select(G, total_controllers_budget):
    """
    Implements the hybrid RL-RCP selection logic:
    1. Divide into communities.
    2. Allocate budget.
    3. For each community:
       - Select 1st node using RL Model.
       - Select remaining nodes using K-Median (given the first one).
    """
    communities = list(nx.connected_components(G))
    
    # Filter out empty communities just in case
    communities = [list(c) for c in communities if len(c) > 0]
    if not communities:
        return []

    # Sort communities by size to prioritize larger ones
    communities.sort(key=len, reverse=True)
    
    allocated_count = 0
    allocations = []
    
    # 1. Minimum allocation: Each component gets at least 1 if budget allows
    for i in range(len(communities)):
        if allocated_count < total_controllers_budget:
            allocations.append(1)
            allocated_count += 1
        else:
            allocations.append(0)
            
    # 2. Proportional allocation for remaining budget
    remaining_budget = total_controllers_budget - allocated_count
    
    if remaining_budget > 0:
        total_nodes = G.number_of_nodes()
        for i, nodes in enumerate(communities):
            if remaining_budget <= 0: break
            
            # Simple proportional share
            share = int((len(nodes) / total_nodes) * total_controllers_budget)
            # Subtract what we already gave (1)
            extra = max(0, share - allocations[i])
            
            take = min(remaining_budget, extra)
            allocations[i] += take
            remaining_budget -= take
            
    # 3. If still budget left (due to rounding), give to largest communities
    if remaining_budget > 0:
        for i in range(len(communities)):
            if remaining_budget <= 0: break
            # Don't give more than community size
            if allocations[i] < len(communities[i]):
                allocations[i] += 1
                remaining_budget -= 1

    final_controllers = []
    
    model = load_or_train_model()
    
    # Execute Selection per Community
    for i, nodes in enumerate(communities):
        num_controllers = allocations[i]
        if num_controllers > 0:
            subgraph = G.subgraph(nodes).copy()
            
            # 1. Select FIRST controller using RL
            rl_controllers = predict(subgraph, 1, model)
            final_controllers.extend(rl_controllers)
            
            # 2. Select REMAINING controllers using K-Median (if needed)
            remaining_needed = num_controllers - 1
            if remaining_needed > 0:
                # Use greedy/k-median approach to pick best additional nodes
                # considering the RL node is already selected.
                additional = k_median_vectorized_subset(subgraph, nodes, remaining_needed, rl_controllers, is_weight=0)
                final_controllers.extend(additional)
                
    return final_controllers

def evaluate(model, graphs):
    model.eval()
    total_reward = 0
    with torch.no_grad():
        for G in graphs:
            if G.number_of_nodes() < 2: continue
            x, node_list = get_node_features(G)
            # Greedy selection for evaluation
            k = 1
            mask = torch.zeros(len(node_list), dtype=torch.bool)
            selected_indices = []
            for _ in range(k):
                probs = model(x, mask)
                action = torch.argmax(probs)
                selected_indices.append(action.item())
                mask[action.item()] = True
            centers = [node_list[i] for i in selected_indices]
            reward = calculate_reward(G, centers)
            total_reward += reward
    return total_reward / len(graphs) if graphs else 0

def train_offline(graphs_list, epochs=100, save_path='models/rl_agent.pth'):
    # Split dataset: 80% Train, 20% Test
    random.shuffle(graphs_list)
    split_idx = int(len(graphs_list) * 0.8)
    train_graphs = graphs_list[:split_idx]
    test_graphs = graphs_list[split_idx:]
    
    print(f"Total Graphs: {len(graphs_list)}")
    print(f"Training Set: {len(train_graphs)} graphs")
    print(f"Testing Set:  {len(test_graphs)} graphs")
    
    # Increased hidden_dim to 64
    model = MLPPolicy(num_features=3, hidden_dim=64, output_dim=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print(f"Starting offline training (Deep MLP Policy, {epochs} Epochs)...")
    
    for epoch in range(epochs):
        model.train()
        train_reward = 0
        random.shuffle(train_graphs)
        
        for G in train_graphs:
            if G.number_of_nodes() < 2: continue
            
            x, node_list = get_node_features(G)
            k = 1 
            
            log_probs = []
            selected_indices = []
            mask = torch.zeros(len(node_list), dtype=torch.bool)
            
            for _ in range(k):
                probs = model(x, mask)
                m = Categorical(probs)
                action = m.sample()
                
                selected_indices.append(action.item())
                log_probs.append(m.log_prob(action))
                
                mask = mask.clone()
                mask[action.item()] = True
                
            centers = [node_list[i] for i in selected_indices]
            reward = calculate_reward(G, centers)
            train_reward += reward
            
            loss = []
            for log_prob in log_probs:
                loss.append(-log_prob * reward)
            
            optimizer.zero_grad()
            if loss:
                sum(loss).backward()
                optimizer.step()
                
        avg_train_reward = train_reward / len(train_graphs) if train_graphs else 0
        avg_test_reward = evaluate(model, test_graphs)
        
        print(f"Epoch {epoch+1}/{epochs} | Train Reward: {avg_train_reward:.4f} | Test Reward: {avg_test_reward:.4f}")
        
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

def train_offline_single(G, k, episodes):
    x, node_list = get_node_features(G)
    model = MLPPolicy(num_features=3, hidden_dim=64, output_dim=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    best_reward = -1.0
    best_centers = []
    
    for episode in range(episodes):
        selected_indices = []
        log_probs = []
        mask = torch.zeros(len(node_list), dtype=torch.bool)
        for _ in range(k):
            probs = model(x, mask)
            m = Categorical(probs)
            action = m.sample()
            selected_indices.append(action.item())
            log_probs.append(m.log_prob(action))
            mask = mask.clone()
            mask[action.item()] = True
        centers = [node_list[i] for i in selected_indices]
        reward = calculate_reward(G, centers)
        if reward > best_reward:
            best_reward = reward
            best_centers = centers
        loss = []
        for log_prob in log_probs:
            loss.append(-log_prob * reward)
        optimizer.zero_grad()
        if loss:
            sum(loss).backward()
            optimizer.step()
            
    if not best_centers and k > 0:
        best_centers = random.sample(list(G.nodes()), k)
    return best_centers
