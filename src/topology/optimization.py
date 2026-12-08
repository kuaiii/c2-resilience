# -*- coding: utf-8 -*-
import networkx as nx
import numpy as np
import random
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs
from scipy.linalg import eig
from tqdm import tqdm

# ----------------- Genetic Algorithm -----------------

class GeneticAlgorithm:
    def __init__(self, population_size, evaluator, max_generations, mutation_rate, nodes, edges):
        self.population_size = population_size
        self.evaluator = evaluator
        self.max_generations = max_generations
        self.mutation_rate = mutation_rate
        self.nodes = nodes
        self.edges = edges
        
    def generate_adjacency_matrix(self):
        adj_matrix = np.zeros((self.nodes, self.nodes), dtype=int)
        possible_edges = [(i, j) for i in range(self.nodes) for j in range(i + 1, self.nodes)]
        selected_edges = random.sample(possible_edges, self.edges)
        for i, j in selected_edges:
            adj_matrix[i, j] = 1
            adj_matrix[j, i] = 1
        return adj_matrix
    
    def initialize_population(self):
        population = []
        for _ in range(self.population_size):
            adj_matrix = self.generate_adjacency_matrix()
            population.append(adj_matrix)
        return population
    
    def evaluate_population(self, population, alpha=0.3, beta=0.3):
        resilience = ResilienceNetworkOptimizer(
            self.nodes,
            self.edges,
            alpha,
            beta,
        )
        fitness_values = [resilience.evaluate_network(individual) for individual in population]
        fitness_values = [f if not (np.isnan(f) or np.isinf(f)) else -np.inf for f in fitness_values]
        return fitness_values
     
    def select_parents(self, population, fitness_values):
        min_fitness = min(fitness_values)
        if min_fitness < 0:
            fitness_values = [f - min_fitness + 1 for f in fitness_values]
        
        total_fitness = sum(fitness_values)
        if total_fitness == 0:
            return random.choice(population), random.choice(population)

        probabilities = [f / total_fitness for f in fitness_values]
        if np.any(np.isnan(probabilities)):
            raise ValueError("Probabilities contain NaN values. Check fitness calculation.")
        
        parents_indices = np.random.choice(len(population), size=2, p=probabilities)
        return population[parents_indices[0]], population[parents_indices[1]]
    
    def crossover(self, parent1, parent2):
        size = parent1.shape[0]
        child1 = parent1.copy()
        child2 = parent2.copy()

        crossover_point = random.randint(1, size - 1)

        for i in range(crossover_point, size):
            child1[i, :] = parent2[i, :]
            child1[:, i] = parent2[:, i]
            child2[i, :] = parent1[i, :]
            child2[:, i] = parent1[:, i]

        child1 = self._adjust_edges(child1)
        child2 = self._adjust_edges(child2)

        return child1, child2
    
    def _adjust_edges(self, adj_matrix):
        edges = [(i, j) for i in range(self.nodes-1) for j in range(i + 1, self.nodes) if adj_matrix[i, j] == 1]
        non_edges = [(i, j) for i in range(self.nodes-1) for j in range(i + 1, self.nodes) if adj_matrix[i, j] == 0]

        current_edges = len(edges)

        while current_edges > self.edges:
            i, j = random.choice(edges)
            adj_matrix[i, j] = 0
            adj_matrix[j, i] = 0
            edges.remove((i, j))
            current_edges -= 1

        while current_edges < self.edges:
            i, j = random.choice(non_edges)
            adj_matrix[i, j] = 1
            adj_matrix[j, i] = 1
            non_edges.remove((i, j))
            current_edges += 1
        return adj_matrix

    def mutate(self, individual):
        adj_matrix = individual.copy()
        if random.random() < self.mutation_rate:
            edges = [(i, j) for i in range(self.nodes-1) for j in range(i + 1, self.nodes) if adj_matrix[i, j] == 1]
            non_edges = [(i, j) for i in range(self.nodes-1) for j in range(i + 1, self.nodes) if adj_matrix[i, j] == 0]

            num_mutations = int(self.mutation_rate * self.nodes)
            
            for _ in range(num_mutations):
                if len(edges) > 0 and len(non_edges) > 0:
                    i, j = random.choice(edges)
                    adj_matrix[i, j] = 0
                    adj_matrix[j, i] = 0
                    edges.remove((i, j))
                  
                    i, j = random.choice(non_edges)
                    adj_matrix[i, j] = 1
                    adj_matrix[j, i] = 1
                    non_edges.remove((i, j))

        return adj_matrix
    
    def optimize(self):
        population = self.initialize_population()
        best_fitness = float('-inf')
        best_solution = None

        for generation in range(self.max_generations):
            fitness_scores = self.evaluate_population(population)
            
            max_fitness_idx = np.argmax(fitness_scores)
            if fitness_scores[max_fitness_idx] > best_fitness:
                best_fitness = fitness_scores[max_fitness_idx]
                best_solution = population[max_fitness_idx]
            
            new_population = []
            for _ in range(self.population_size // 2):
                parent1, parent2 = self.select_parents(population, fitness_scores)
                child1, child2 = self.crossover(parent1, parent2)
                child1 = self.mutate(child1)
                child2 = self.mutate(child2)
                new_population.extend([child1, child2])

            population = new_population

        return best_solution, best_fitness

class ResilienceNetworkOptimizer():
    def __init__(self, N, L, alpha, beta):
        self.nodes = N
        self.edges = L
        self.alpha = alpha
        self.beta = beta
        
        full_adj = np.ones((self.nodes, self.nodes)) - np.eye(self.nodes)
        self.nc_max = self.calculate_natural_connectivity(full_adj)
        self.mu_max = self.calculate_degree_variance(full_adj)
    
    def calculate_natural_connectivity(self, adj_matrix):
        adj_matrix = adj_matrix.astype(np.float64)
        try:
            if self.nodes <= 100: 
                eigenvalues = eig(adj_matrix, left=False, right=False)
            else:
                try:
                    eigenvalues = eig(adj_matrix, left=False, right=False)
                except:
                     eigenvalues = eig(adj_matrix, left=False, right=False)

            evals = eigenvalues.real
            max_eval = np.max(evals)
            nc = max_eval + np.log(np.sum(np.exp(evals - max_eval))) - np.log(len(evals))
            return nc
        except Exception as e:
            print(f"Error calculating NC: {e}")
            return 0
    
    def calculate_largest_component(self, adj_matrix):
        from scipy.sparse.csgraph import connected_components
        n_components, labels = connected_components(csr_matrix(adj_matrix), directed=False, return_labels=True)
        counts = np.bincount(labels)
        return np.max(counts)
    
    def calculate_degree_variance(self, adj_matrix):
        degrees = np.sum(adj_matrix, axis=1)
        mean_degree = np.mean(degrees)
        degree_variance = np.mean((degrees - mean_degree) ** 2)
        return degree_variance
    
    def evaluate_network(self, adj_matrix):
        sg = self.calculate_largest_component(adj_matrix)
        mu = self.calculate_degree_variance(adj_matrix)
        nc = self.calculate_natural_connectivity(adj_matrix)
        
        nc_max = self.nc_max
        mu_max = self.mu_max

        if nc_max == 0: nc_max = 1e-9
        if mu_max == 0: mu_max = 1e-9

        fitness = (self.alpha * (nc/nc_max) + 
                self.beta * (sg/self.nodes) - 
                (1-self.alpha-self.beta) * (mu/mu_max))
        return fitness

def solution(nodes, edges):
    population_size = 10
    max_generations = 300
    mutation_rate = 0.2
    alpha = 0.4
    beta = 0.4
    print("  遗传算法优化网络结构")
    evaluator = ResilienceNetworkOptimizer(
        N=nodes,
        L=edges,
        alpha=alpha,
        beta=beta
    )
    ga = GeneticAlgorithm(
        population_size=population_size,
        evaluator=evaluator,
        max_generations=max_generations,
        mutation_rate=mutation_rate,
        nodes=nodes,
        edges=edges
    )
    best_solution, best_fitness = ga.optimize()
    return best_solution, best_fitness

class OnionOptimizer:
    def __init__(self, G):
        self.G = G

    def robustness_measure(self, G, attack_type="HDA"):
        """
        计算网络鲁棒性 R (R-index)
        R = 1/N * sum(S(q))
        
        Parameters:
        G: networkx.Graph
        attack_type: str - "HDA" (High Degree Attack) or "RA" (Random Attack)
        
        Returns:
        float: 鲁棒性 R 值
        """
        N = G.number_of_nodes()
        nodes = list(G.nodes())
        
        if attack_type == "HDA":
            # 按度数降序排序
            nodes_sorted = sorted(nodes, key=lambda n: G.degree(n), reverse=True)
        else:
            # 随机排序
            nodes_sorted = random.sample(nodes, len(nodes))
            
        sum_S = 0.0
        G_temp = G.copy()
        
        # 初始最大连通分量大小
        if len(G_temp) > 0:
            largest_cc = len(max(nx.connected_components(G_temp), key=len))
            sum_S += largest_cc
        
        # 逐步移除节点
        for node in nodes_sorted[:-1]: # 最后一个节点移除后大小为0，不需要计算
            G_temp.remove_node(node)
            if len(G_temp) > 0:
                largest_cc = len(max(nx.connected_components(G_temp), key=len))
                sum_S += largest_cc
            else:
                break
                
        return sum_S / (N * N)

    def optimize_network(self, max_iterations=10000, threshold=0.0, tolerance=0.01, verbose=True):
        """
        通过边交换优化网络的鲁棒性 (ONION Structure)
        
        Parameters:
        max_iterations: int - 最大迭代次数
        threshold: float - 接受交换的阈值
        tolerance: float - 收敛容差
        verbose: bool - 是否显示进度
        
        Returns:
        networkx.Graph - 优化后的网络
        """
        G_optimized = self.G.copy()
        R_old = self.robustness_measure(G_optimized, attack_type="HDA")
        
        if verbose:
            print(f"  初始鲁棒性: {R_old:.4f}")
            print(f"  开始优化 ONION 结构...")
            
        # 跟踪最近的改进
        recent_improvements = []
        last_check_point = 0
        
        # 使用 tqdm 显示进度条
        iterator = range(max_iterations)
        if verbose:
            iterator = tqdm(iterator, desc="Onion Optimization", disable=not verbose)
            
        for i in iterator:
            # 随机选择两条边
            edges = list(G_optimized.edges())
            if len(edges) < 2:
                break
                
            edge1, edge2 = random.sample(edges, 2)
            u, v = edge1
            x, y = edge2
            
            # 避免选择相邻的边和自环 (确保涉及4个不同的节点)
            if len({u, v, x, y}) < 4:
                continue
                
            # 尝试交换: (u,v), (x,y) -> (u,x), (v,y) 或 (u,y), (v,x)
            # 这里随机选择一种重连方式
            if random.random() < 0.5:
                new_edge1 = (u, x)
                new_edge2 = (v, y)
            else:
                new_edge1 = (u, y)
                new_edge2 = (v, x)
                
            # 确保新边不会形成重复边
            if G_optimized.has_edge(*new_edge1) or G_optimized.has_edge(*new_edge2):
                continue
            
            # 临时移除旧边
            G_optimized.remove_edge(u, v)
            G_optimized.remove_edge(x, y)
            
            # 添加新边
            G_optimized.add_edge(*new_edge1)
            G_optimized.add_edge(*new_edge2)
            
            # 计算新的鲁棒性
            R_new = self.robustness_measure(G_optimized, attack_type="HDA")
            
            # 判断是否接受交换 (贪婪策略：只接受改进)
            if R_new > R_old + threshold:
                # 接受交换
                R_old = R_new
                recent_improvements.append(R_new - R_old)
            else:
                # 拒绝交换，恢复原始边
                G_optimized.remove_edge(*new_edge1)
                G_optimized.remove_edge(*new_edge2)
                G_optimized.add_edge(u, v)
                G_optimized.add_edge(x, y)
                recent_improvements.append(0)
            
            # 每1000次迭代检查一次收敛情况
            if i - last_check_point >= 1000:
                last_check_point = i
                recent_improvement = sum(recent_improvements[-1000:] if recent_improvements else [0])
                
                # 如果改进非常小，认为已收敛
                if recent_improvement < tolerance * R_old and i > 2000:
                    if verbose:
                        pass
                    break
                    
        if verbose:
            print(f"  最终鲁棒性: {R_old:.4f}")
            
        return G_optimized

def construct_Three(G, controllers_rate):
    nodes_num = G.number_of_nodes()
    edges_num = G.number_of_edges()
    best_solution, best_fitness = solution(nodes_num, edges_num)
    G = nx.from_numpy_array(best_solution)
    return G

def construct_onion(G, max_iter=2000):
    """
    构建 ONION 结构的优化网络 (G5)
    """
    optimizer = OnionOptimizer(G)
    # 为了演示速度，这里默认 max_iterations 设为较小值，实际使用可调大
    G_onion = optimizer.optimize_network(max_iterations=max_iter, verbose=True)
    return G_onion
