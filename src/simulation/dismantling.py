# -*- coding: utf-8 -*-
import networkx as nx
import random
from src.analysis.metrics import coverage_compute2, weight_efficiency_compute, max_component_size_compute

def node_attack(G, nodes_num, centers, flag):
    """
    Simulate node attacks and measure network robustness under several attack modes.
    The function removes nodes one by one and records the GCC ratio after each step.
    
    Logic:
    1. Attack: remove the chosen node.
    2. Cascade failure: a component without a controller loses all of its nodes.
    3. Metric: the GCC counts only valid nodes, meaning nodes in a component that holds a controller.
    
    Args:
        G (nx.Graph): Network graph. It is modified in place, so pass a copy.
        nodes_num (int): Initial total node count, used to normalize the metrics.
        centers (list): Initial controller node IDs.
        flag (int/float): Attack mode flag.
            0: Targeted attack - always remove the node with the highest degree centrality.
            2: Hybrid attack - 20% chance of a targeted attack, 80% chance of a random attack.
            Other (e.g. 1): Random attack - remove one random node.
    
    Returns:
        tuple: (cover_nodes, x_when_y_zero)
    """
    # Record list. Initial state: GCC ratio 1, removed ratio 0
    cover_nodes = [(1, 0)]
    x_when_y_zero = None
    
    # Convert to a set for faster lookup and removal
    centers = set(centers)
    
    # Remove nodes until the graph is empty or a stop condition is met
    while len(G.nodes()) > 0:
        # -------------------------------------------------------
        # 1. Pick the node to attack
        # -------------------------------------------------------
        if flag == 0:
            # Targeted attack: pick the node with the highest degree centrality
            degree_centrality = nx.degree_centrality(G)
            node = max(degree_centrality, key=degree_centrality.get)
        elif flag == 2:
            # Hybrid attack: draw a random number to pick targeted or random
            random_number = random.random()
            if random_number < 0.2:
                degree_centrality = nx.degree_centrality(G)
                node = max(degree_centrality, key=degree_centrality.get)
            else:
                node = random.choice(list(G.nodes()))
        else:
            # Random attack
            node = random.choice(list(G.nodes()))
            
        # -------------------------------------------------------
        # 2. Remove the node
        # -------------------------------------------------------
        G.remove_node(node)
        if node in centers:
            centers.remove(node)
            
        # -------------------------------------------------------
        # 3. Cascade failure (partition check)
        # -------------------------------------------------------
        # After each attack, look at all connected components.
        # A component with no controller is treated as failed.
        # Its nodes still exist physically but no longer serve any function.
        # To model that functional failure, the nodes are removed from the graph.
        # Physical removal is used here because failed nodes cannot forward traffic.
        
        components = list(nx.connected_components(G))
        nodes_to_cascade_remove = []
        
        valid_components = []
        
        for comp in components:
            # Check whether the component holds at least one controller
            if centers.isdisjoint(comp):
                # No controller inside, so the whole component fails
                nodes_to_cascade_remove.extend(list(comp))
            else:
                # Component is valid
                valid_components.append(comp)
        
        # Run the cascade removals
        for inode in nodes_to_cascade_remove:
            G.remove_node(inode)
            # A failed component holds no centers, but check anyway
            if inode in centers:
                centers.remove(inode)
                
        # -------------------------------------------------------
        # 4. Record the current state
        # -------------------------------------------------------
        if G.number_of_nodes() == 0:
            # Graph is empty
            x_val = (nodes_num - 0) / nodes_num # every node removed
            cover_nodes.append((0, x_val))
            if x_when_y_zero is None:
                x_when_y_zero = x_val
            break
        else:
            # Get the giant connected component (GCC)
            # valid_components was collected before the cascade removals and only
            # whole components were dropped, so the largest entry is the current GCC.
            if valid_components:
                num_nodes_largest_component = len(max(valid_components, key=len))
            else:
                num_nodes_largest_component = 0
                
            nn = num_nodes_largest_component / nodes_num  # y: GCC ratio
            x_val = (nodes_num - len(G.nodes())) / nodes_num # x: removed ratio (attacked + cascade removed)
            
            # About the x axis:
            # Does x count attacked nodes or all failed nodes?
            # This code uses len(G.nodes()), so x is the total failure ratio.
            # That is common in cascade failure models.
            
            cover_nodes.append((nn, x_val))
            
            # -------------------------------------------------------
            # 5. Check the stop condition
            # -------------------------------------------------------
            # GCC ratio 0 means the network has collapsed
            # Only the exact value 0 is tested here, no tolerance
            if nn == 0:
                if x_when_y_zero is None:
                    x_when_y_zero = x_val
                break
                
    return cover_nodes, x_when_y_zero
