# -*- coding: utf-8 -*-
import networkx as nx

# 计算有权网络的最短路径
def get_shortest_dist(G, source, dest):
    try:
        path = nx.shortest_path(G, source, dest, 'weight')
        dist = 0.0
        for x in range(len(path)-1):
            dist += G[path[x]][path[x+1]]['weight']
        return dist
    except nx.NetworkXNoPath:
        return float('inf')

# 覆盖率计算
# 每个节点都有固定的控制器
def coverage_compute1(G, centers, assignments):
    # communities = list(nx.connected_components(G))
    count = 0
    center_num = len(centers)
    for node in G.nodes():
        if assignments[node] < center_num:
            if nx.has_path(G, node, centers[assignments[node]]):
                count += 1
    return count / G.number_of_nodes()

# 覆盖率计算
# 原理：基于连通分量。只要一个连通分量中包含至少一个控制器，
# 该分量内的所有节点都被视为“已覆盖”（可达）。
def coverage_compute2(G, centers):
    current_total_nodes = G.number_of_nodes()
    if current_total_nodes == 0:
        return 0.0
        
    # 获取图中所有的连通分量
    communities = list(nx.connected_components(G))
    centers_set = set(centers)
    count = 0
    
    # 遍历每个连通分量
    for community in communities:
        # isdisjoint返回True表示无交集。
        # not isdisjoint 表示有交集，即该社区内至少有一个控制器
        if not centers_set.isdisjoint(community):
            count += len(community)
            
    # 修正：返回绝对数量，以便在主程序中统一进行归一化处理（除以初始节点数）
    # 这样可以保证单调性
    return count

# 网络传输效率计算
# 定义为：(节点到最近控制器的效率之和) + (控制器之间的互联效率之和)
# 效率 = 1 / 最短路径距离
# 注意：此函数返回的是累加值，未进行归一化处理。
def weight_efficiency_compute(G, centers):
    efficiency = 0.
    
    # 1. 计算【节点-控制器】通信效率
    # 对于每个非控制器节点，找到离它最近的控制器，计算距离倒数
    for node in G.nodes():
        if node not in centers:
            min_dis = float('inf')
            
            # 遍历所有控制器，找最近的一个
            for center in centers:
                # 优化：先尝试获取距离，捕获异常，比先has_path再计算更快
                try:
                    # 使用 helper 函数计算带权距离
                    # 若无路经，get_shortest_dist 应返回 float('inf')
                    if nx.has_path(G, node, center):
                        temp_dis = get_shortest_dist(G, node, center)
                        if temp_dis < min_dis:
                            min_dis = temp_dis
                except Exception:
                    pass
            
            # 只有当节点能连接到至少一个控制器时，才计算效率
            if min_dis != 0 and min_dis != float('inf'):
                efficiency += 1 / min_dis

    # 2. 计算【控制器-控制器】同步效率
    # 计算所有控制器对之间的距离倒数
    center_num = len(centers)
    temp = 0.
    for i in range(center_num):
        source = centers[i]
        # 只计算 j > i 的部分，避免重复计算 (i, j) 和 (j, i)
        for j in range(i + 1, center_num):
            dest = centers[j]
            if nx.has_path(G, source, dest):
                d = get_shortest_dist(G, source, dest)
                if d != 0:
                    temp += 1 / d
                    
    # 返回两部分效率之和
    return efficiency + temp

# 计算含控制器的最大联通子图大小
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
