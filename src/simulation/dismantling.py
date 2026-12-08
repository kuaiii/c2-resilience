# -*- coding: utf-8 -*-
import networkx as nx
import random
from src.analysis.metrics import coverage_compute2, weight_efficiency_compute, max_component_size_compute

def node_attack(G, nodes_num, centers, flag):
    """
    执行节点攻击模拟，评估网络在不同攻击模式下的鲁棒性。
    该函数模拟节点的逐步移除，并记录网络性能（最大连通子图比例）的变化。
    
    逻辑修正：
    1. 攻击逻辑：移除目标节点。
    2. 级联失效：如果节点所在连通分量中没有控制器，则该分量内所有节点失效。
    3. 性能计算：GCC 仅计算那些“有效”的节点（即属于某个包含控制器的连通分量）。
    
    Args:
        G (nx.Graph): 网络图对象（将被修改，建议传入副本）。
        nodes_num (int): 初始网络的总节点数，用于计算归一化指标。
        centers (list): 初始选定的控制器节点 ID 列表。
        flag (int/float): 攻击模式标志。
            0: 蓄意攻击 (Targeted Attack) - 始终移除当前网络中度中心性最高的节点。
            2: 混合攻击 (Hybrid Attack) - 20% 概率执行蓄意攻击，80% 概率执行随机攻击。
            Other (e.g., 1): 随机攻击 (Random Attack) - 随机移除一个节点。
    
    Returns:
        tuple: (cover_nodes, x_when_y_zero)
    """
    # 初始化记录列表，初始状态：GCC比例为1，移除比例为0
    cover_nodes = [(1, 0)]
    x_when_y_zero = None
    
    # 转换为集合以提高查找和删除效率
    centers = set(centers)
    
    step_count = 0
    
    # 循环移除节点直到网络为空或满足终止条件
    while len(G.nodes()) > 0:
        step_count += 1
        # -------------------------------------------------------
        # 1. 选择要攻击的节点
        # -------------------------------------------------------
        if flag == 0:
            # 蓄意攻击：选择度中心性最高的节点
            node_betweenness = nx.degree_centrality(G)
            node = max(node_betweenness, key=node_betweenness.get)
        elif flag == 2:
            # 混合攻击：概率性选择蓄意或随机
            random_number = random.random()
            if random_number < 0.2:
                node_betweenness = nx.degree_centrality(G)
                node = max(node_betweenness, key=node_betweenness.get)
            else:
                node = random.choice(list(G.nodes()))
        else:
            # 随机攻击
            node = random.choice(list(G.nodes()))
            
        # -------------------------------------------------------
        # 2. 执行节点移除
        # -------------------------------------------------------
        G.remove_node(node)
        if node in centers:
            centers.remove(node)
            
        # -------------------------------------------------------
        # 3. 级联失效逻辑 (Partitioning Check)
        # -------------------------------------------------------
        # 在每次攻击后，检查所有连通分量。
        # 如果一个连通分量中不包含任何控制器，则该分量被视为“失效”。
        # 虽然物理上节点还在，但功能上已瘫痪。
        # 为了模拟这种功能性失效，我们将其从图中移除，或者在计算 GCC 时忽略它们。
        # 这里采用物理移除策略，因为失效节点通常无法转发流量，相当于离线。
        
        components = list(nx.connected_components(G))
        nodes_to_cascade_remove = []
        
        valid_components = []
        
        for comp in components:
            # 检查该组件是否包含至少一个控制器
            if centers.isdisjoint(comp):
                # 如果没有交集（即组件内无控制器），则该组件失效
                nodes_to_cascade_remove.extend(list(comp))
            else:
                # 组件有效
                valid_components.append(comp)
        
        # 执行级联移除
        for inode in nodes_to_cascade_remove:
            G.remove_node(inode)
            # 理论上失效组件里肯定没有 centers，但为了安全起见检查一下
            if inode in centers:
                centers.remove(inode)
                
        # -------------------------------------------------------
        # 4. 记录当前状态
        # -------------------------------------------------------
        if G.number_of_nodes() == 0:
            # 网络已空
            x_val = (nodes_num - 0) / nodes_num # 全部移除
            cover_nodes.append((0, x_val))
            if x_when_y_zero is None:
                x_when_y_zero = x_val
            break
        else:
            # 计算最大连通子图 (GCC)
            # 注意：经过步骤3的筛选，G中剩下的都是属于“有控制器组件”的节点
            # 所以直接计算 G 的最大连通分量即可
            try:
                # valid_components 已经计算过了，可以直接用，避免重复计算
                # 但由于刚才移除了节点，G 的状态变了（虽然移除的是独立的组件，不影响其他组件）
                # 重新计算最稳妥，或者直接用 valid_components 中最大的
                if valid_components:
                    largest_cc = max(valid_components, key=len)
                    num_nodes_largest_component = len(largest_cc)
                else:
                    num_nodes_largest_component = 0
            except ValueError:
                num_nodes_largest_component = 0
                
            nn = num_nodes_largest_component / nodes_num  # y值：GCC比例
            x_val = (nodes_num - len(G.nodes())) / nodes_num # x值：移除比例 (这里 x 包括了被攻击移除 + 级联失效移除的)
            
            # 修正 x 轴计算：
            # 通常 x 轴表示“被攻击移除的节点数”还是“总失效节点数”？
            # 这里的代码逻辑一直是用 len(G.nodes())，意味着 x 轴是“总失效比例”。
            # 这在级联失效模型中是常见的。
            
            cover_nodes.append((nn, x_val))
            
            # -------------------------------------------------------
            # 5. 终止条件检查
            # -------------------------------------------------------
            # 如果 GCC 比例降至 0 (或者极小值)，视为网络崩溃
            # 原代码用 0.2，这里改为更严格的判断，或者保持一致
            if nn == 0:
                if x_when_y_zero is None:
                    x_when_y_zero = x_val
                break
                
    return cover_nodes, x_when_y_zero
