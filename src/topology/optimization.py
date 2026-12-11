# -*- coding: utf-8 -*-
import networkx as nx
import numpy as np
import random
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs
from scipy.linalg import eig
from tqdm import tqdm

# ----------------- Genetic Algorithm -----------------

# Fitness weights used for the reported experiments: alpha for natural
# connectivity, beta for the largest component, the remainder for degree variance.
FITNESS_ALPHA = 0.3
FITNESS_BETA = 0.3


class GeneticAlgorithm:
    def __init__(self, population_size, max_generations, mutation_rate, nodes, edges):
        self.population_size = population_size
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
    
    def evaluate_population(self, population):
        resilience = ResilienceNetworkOptimizer(
            self.nodes,
            self.edges,
            FITNESS_ALPHA,
            FITNESS_BETA,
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
    print("  Genetic algorithm optimizing network structure")
    ga = GeneticAlgorithm(
        population_size=population_size,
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
        Compute network robustness R (R-index).
        R = sum(S(q)) / N^2, where S(q) is the largest component size after q removals.

        Parameters:
        G: networkx.Graph
        attack_type: str - "HDA" (High Degree Attack) or "RA" (Random Attack)

        Returns:
        float: robustness R value
        """
        N = G.number_of_nodes()
        nodes = list(G.nodes())
        
        if attack_type == "HDA":
            # Sort by degree in descending order
            nodes_sorted = sorted(nodes, key=lambda n: G.degree(n), reverse=True)
        else:
            # Random order
            nodes_sorted = random.sample(nodes, len(nodes))
            
        sum_S = 0.0
        G_temp = G.copy()
        
        # Initial largest connected component size
        if len(G_temp) > 0:
            largest_cc = len(max(nx.connected_components(G_temp), key=len))
            sum_S += largest_cc
        
        # Remove nodes one by one
        for node in nodes_sorted[:-1]: # after the last removal the size is 0, so skip it
            G_temp.remove_node(node)
            if len(G_temp) > 0:
                largest_cc = len(max(nx.connected_components(G_temp), key=len))
                sum_S += largest_cc
            else:
                break
                
        return sum_S / (N * N)

    def optimize_network(self, max_iterations=10000, threshold=0.0, tolerance=0.01, verbose=True):
        """
        Improve network robustness by edge swaps (ONION structure).

        Parameters:
        max_iterations: int - maximum number of iterations
        threshold: float - threshold for accepting a swap
        tolerance: float - convergence tolerance
        verbose: bool - whether to show progress

        Returns:
        networkx.Graph - optimized network
        """
        G_optimized = self.G.copy()
        R_old = self.robustness_measure(G_optimized, attack_type="HDA")
        
        if verbose:
            print(f"  Initial robustness: {R_old:.4f}")
            print(f"  Starting ONION structure optimization...")
            
        # Track recent improvements
        recent_improvements = []
        last_check_point = 0
        
        # Use tqdm to show a progress bar
        iterator = range(max_iterations)
        if verbose:
            iterator = tqdm(iterator, desc="Onion Optimization", disable=not verbose)
            
        for i in iterator:
            # Pick two random edges
            edges = list(G_optimized.edges())
            if len(edges) < 2:
                break
                
            edge1, edge2 = random.sample(edges, 2)
            u, v = edge1
            x, y = edge2
            
            # Skip adjacent edges and self-loops (require 4 distinct nodes)
            if len({u, v, x, y}) < 4:
                continue
                
            # Try a swap: (u,v), (x,y) -> (u,x), (v,y) or (u,y), (v,x)
            # Pick one of the two rewiring options at random
            if random.random() < 0.5:
                new_edge1 = (u, x)
                new_edge2 = (v, y)
            else:
                new_edge1 = (u, y)
                new_edge2 = (v, x)
                
            # Make sure the new edges do not duplicate existing edges
            if G_optimized.has_edge(*new_edge1) or G_optimized.has_edge(*new_edge2):
                continue
            
            # Temporarily remove the old edges
            G_optimized.remove_edge(u, v)
            G_optimized.remove_edge(x, y)
            
            # Add the new edges
            G_optimized.add_edge(*new_edge1)
            G_optimized.add_edge(*new_edge2)
            
            # Compute the new robustness
            R_new = self.robustness_measure(G_optimized, attack_type="HDA")
            
            # Accept the swap only if it improves robustness (greedy)
            gain = R_new - R_old
            if gain > threshold:
                # Accept the swap
                recent_improvements.append(gain)
                R_old = R_new
            else:
                # Reject the swap and restore the original edges
                G_optimized.remove_edge(*new_edge1)
                G_optimized.remove_edge(*new_edge2)
                G_optimized.add_edge(u, v)
                G_optimized.add_edge(x, y)
                recent_improvements.append(0)
            
            # Check convergence every 1000 iterations
            if i - last_check_point >= 1000:
                last_check_point = i
                recent_improvement = sum(recent_improvements[-1000:] if recent_improvements else [0])
                
                # Treat a very small improvement as convergence
                if recent_improvement < tolerance * R_old and i > 2000:
                    break
                    
        if verbose:
            print(f"  Final robustness: {R_old:.4f}")
            
        return G_optimized

def construct_Three(G, controllers_rate):
    nodes_num = G.number_of_nodes()
    edges_num = G.number_of_edges()
    best_solution, best_fitness = solution(nodes_num, edges_num)
    G = nx.from_numpy_array(best_solution)
    return G

def construct_onion(G, max_iter=2000):
    """
    Build the ONION-structure optimized network (G5).
    """
    optimizer = OnionOptimizer(G)
    # max_iterations is kept small here for speed; raise it for real runs
    G_onion = optimizer.optimize_network(max_iterations=max_iter, verbose=True)
    return G_onion
