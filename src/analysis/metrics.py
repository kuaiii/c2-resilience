# -*- coding: utf-8 -*-
import networkx as nx

# Compute shortest path in a weighted network
def get_shortest_dist(G, source, dest):
    try:
        path = nx.shortest_path(G, source, dest, 'weight')
        dist = 0.0
        for x in range(len(path)-1):
            dist += G[path[x]][path[x+1]]['weight']
        return dist
    except nx.NetworkXNoPath:
        return float('inf')

# Coverage calculation
# Every node has a fixed controller
def coverage_compute1(G, centers, assignments):
    # communities = list(nx.connected_components(G))
    count = 0
    center_num = len(centers)
    for node in G.nodes():
        if assignments[node] < center_num:
            if nx.has_path(G, node, centers[assignments[node]]):
                count += 1
    return count / G.number_of_nodes()

# Coverage calculation
# Method: based on connected components. If a component contains at
# least one controller, all nodes in it count as covered (reachable).
def coverage_compute2(G, centers):
    current_total_nodes = G.number_of_nodes()
    if current_total_nodes == 0:
        return 0.0
        
    # Get all connected components of the graph
    communities = list(nx.connected_components(G))
    centers_set = set(centers)
    count = 0
    
    # Loop over each connected component
    for community in communities:
        # isdisjoint returns True when there is no overlap.
        # not isdisjoint means an overlap: this component has at least one controller
        if not centers_set.isdisjoint(community):
            count += len(community)
            
    # Fix: return the absolute count so the main program normalizes once (divide by initial node count)
    # This keeps monotonicity
    return count

# Network transfer efficiency
# Defined as: (sum of node-to-nearest-controller efficiency) + (sum of controller-to-controller efficiency)
# Efficiency = 1 / shortest path distance
# Note: this function returns a raw sum, not normalized.
def weight_efficiency_compute(G, centers):
    efficiency = 0.
    
    # 1. Node-to-controller communication efficiency
    # For each non-controller node, find the nearest controller and take the inverse distance
    for node in G.nodes():
        if node not in centers:
            min_dis = float('inf')
            
            # Loop over all controllers to find the nearest one
            for center in centers:
                # Skip when no path exists, otherwise measure the distance
                try:
                    # Weighted distance via the helper function
                    # Without a path, get_shortest_dist would return float('inf')
                    if nx.has_path(G, node, center):
                        temp_dis = get_shortest_dist(G, node, center)
                        if temp_dis < min_dis:
                            min_dis = temp_dis
                except Exception:
                    pass
            
            # Add efficiency only when the node reaches at least one controller
            if min_dis != 0 and min_dis != float('inf'):
                efficiency += 1 / min_dis

    # 2. Controller-to-controller synchronization efficiency
    # Sum inverse distances over all controller pairs
    center_num = len(centers)
    temp = 0.
    for i in range(center_num):
        source = centers[i]
        # Only j > i, to avoid counting (i, j) and (j, i) twice
        for j in range(i + 1, center_num):
            dest = centers[j]
            if nx.has_path(G, source, dest):
                d = get_shortest_dist(G, source, dest)
                if d != 0:
                    temp += 1 / d
                    
    # Return the sum of the two parts
    return efficiency + temp

# Size of the largest connected component that contains a controller
def max_component_size_compute(G, centers):
    if G.number_of_nodes() == 0:
        return 0
    communities = list(sorted(nx.connected_components(G), key=len, reverse=True))
    for community in communities:
        if not community.isdisjoint(centers):
            return len(community)
    return 0

def get_total_distance(G, nodes, is_weight):
    total_distance = 0
    for node in G.nodes:
        shortest_dist = float('inf')
        for controller in nodes:
            if nx.has_path(G, node, controller):
                if is_weight:
                    dist = nx.shortest_path_length(G, node, controller, weight='weight')
                else:
                    dist = nx.shortest_path_length(G, node, controller)
                shortest_dist = min(shortest_dist, dist)
        total_distance += shortest_dist
    return total_distance
