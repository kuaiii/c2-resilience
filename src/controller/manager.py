# -*- coding: utf-8 -*-
import numpy as np
from math import ceil
from src.controller.strategies import random_select_controllers, RCP
from src.controller.rl_optimizer import train_and_select
from src.simulation.dismantling import node_attack
from src.visualization.result_plotter import plot_different_topo

class ControllerManager:
    def __init__(self, all_G, rate, nodes_num, dataset_name, experiment_id):
        """
        Initialize the controller manager that runs simulations for different topologies and controller deployment strategies.

        Args:
            all_G (dict): Dict of all topologies to evaluate. Keys are topology names (e.g. 'G', 'G1'), values are networkx graphs.
            rate (float): Controller deployment ratio (e.g. 0.1 means 10% of the nodes are controllers).
            nodes_num (int): Total number of nodes in the network.
            dataset_name (str): Dataset name, used in the result path.
            experiment_id (int): Experiment ID, used to tell result paths apart.
        """
        # Unpack the topology dict
        self.all_G = all_G
        self.G = all_G.get('G')    # Original network
        self.G1 = all_G.get('G1')  # Randomly rewired network
        self.G2 = all_G.get('G2')  # Scale-free rewired network (reserved)
        self.G3 = all_G.get('G3')  # Bimodal network
        self.G4 = all_G.get('G4')  # GA-optimized network
        self.G5 = all_G.get('G5')  # Onion-optimized network (G5)
        
        self.rate = rate
        self.nodes_num = nodes_num
        self.dataset_name = dataset_name
        self.experiment_id = experiment_id
        
        # One controller budget for all methods, so they share the same resource limit
        self.controller_num = ceil(nodes_num * rate)
        
        # Plot colors, line styles and markers, extended to 10 entries for the new methods (Onion+Ra, Onion+RL)
        # Added colors: #BCBD22 (Olive), #17BECF (Cyan)
        self.colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B3', '#CCB974', '#64B5CD', '#8C8C8C', '#E377C2', '#BCBD22', '#17BECF']
        self.linestyles = ['-', '--', '-.', ':', '-', '--', '-.', ':', '-', '--']
        self.markers = ['o', 's', '^', 'D', 'v', '+', '*', 'x', 'p', 'h']

    def run_simulation(self, mode, x_values, r_values, iteration_idx, plot_flag=True):
        """
        Run one simulation pass and dispatch to the matching handler for the given attack mode.

        Args:
            mode (str): Attack mode: 'hybrid', 'random' or 'target'.
            x_values (dict): Per-method removed-node ratio at full collapse (x value where y=0).
            r_values (dict): Per-method robustness R value (area under the curve).
            iteration_idx (int): Index of the current simulation iteration.
            plot_flag (bool): Whether to write plot files.

        Returns:
            dict: The updated x_values dict.
        """
        if mode == "hybrid":
            return self._run_specific_attack(mode, x_values, r_values, iteration_idx, plot_flag, "攻击")
        elif mode == "random":
            return self._run_specific_attack(mode, x_values, r_values, iteration_idx, plot_flag, "随机")
        else:
            return self._run_specific_attack(mode, x_values, r_values, iteration_idx, plot_flag, "定向攻击")

    def _process_method(self, G_target, centers, attack_mode, name, X, Y, labels, x_values, r_values):
        """
        Evaluate one deployment strategy: run the attack simulation, compute the metrics and record the data.

        This is the core simulation step. It does the following:
        1. Print the name of the method under evaluation and its topology info.
        2. Call node_attack to simulate node removal.
        3. Compute the robustness metric R (area under the curve).
        4. Append the results (X: removed ratio, Y: largest component ratio) to lists for plotting.
        5. Record the key statistics (collapse point x_zero and R value).

        Args:
            G_target (networkx.Graph): Target topology to evaluate.
            centers (list): Already selected controller nodes.
            attack_mode (int): Attack mode code (0: target, 1: random, 2: hybrid).
            name (str): Display name of the method (e.g. "Baseline", "RCP").
            X (list): Holds the X-axis data of all methods (for plotting).
            Y (list): Holds the Y-axis data of all methods (for plotting).
            labels (list): Holds the legend labels.
            x_values (dict): Global stats dict holding the collapse point data.
            r_values (dict): Global stats dict holding the R values.
        """
        # 1. Print debug info
        print(f"\n--- {name} ---")
        if G_target:
            print(f"Topology: Nodes={G_target.number_of_nodes()}, Edges={G_target.number_of_edges()}")
        print(f"Controllers: {len(centers)}")
        
        # 2. Run the node attack simulation
        # xy_res holds (GCC size, removed ratio) tuples, one per attack step
        # x_zero is the removed ratio at which the network fully collapses (GCC=0)
        xy_res, x_zero = node_attack(G_target.copy(), self.nodes_num, centers.copy(), attack_mode)
        
        # Unpack the simulation results
        x_res, y_res = [xx[1] for xx in xy_res], [xx[0] for xx in xy_res]
        
        # 3. Compute the robustness metric R
        # Use the trapezoid rule to get the area under the curve
        # x_res: removed node ratio (0 -> 1)
        # y_res: remaining largest component ratio (1 -> 0)
        # np.trapz(y, x) integrates y over x
        # With dense enough points and the right x span this gives an accurate area
        
        # Note: if the network collapses early (y drops to 0), x_res may not reach 1.0
        # In that case the rest of the area really is 0, so trapz is still correct
        if len(x_res) > 1:
            # numpy 2 renamed trapz to trapezoid; keep both working
            trapezoid = getattr(np, "trapezoid", np.trapz)
            r_val = trapezoid(y_res, x_res)
        else:
            r_val = 0.0
            
        print(f"r_val: {r_val:.4f}")
        
        # 4. Store plot data
        X.append(x_res)
        Y.append(y_res)
        labels.append(f"{name} (R={r_val:.4f})")
        
        # 5. Store statistics
        if name not in x_values: x_values[name] = []
        if name not in r_values: r_values[name] = []
            
        x_values[name].append(x_zero)
        r_values[name].append(r_val)

    def _run_specific_attack(self, attack_mode_str, x_values, r_values, ijk, plot_flag, plot_title):
        """
        Run all comparison schemes for one attack mode.

        It evaluates these 10 schemes in order:
        1. Baseline: original topology + random deployment
        2. RCP: original topology + E-RCP deployment
        3. Random deployment: random network (G1) + random deployment
        4. Hybrid metric: GA-optimized network (G4) + random deployment
        5. Two-layer: bimodal network (G3) + RL deployment (this paper's method)
        6. Bimodal+Random: bimodal network (G3) + random deployment (ablation: topology effect)
        7. Random+RL: random network (G1) + RL deployment (ablation: RL effect)
        8. GA+RL: GA-optimized network (G4) + RL deployment (combined check)
        9. Onion+Ra: Onion-optimized network (G5) + random deployment (comparison: structure optimization)
        10. Onion+RL: Onion-optimized network (G5) + RL deployment (combined check)

        Args:
            attack_mode_str (str): Attack mode string ('hybrid', 'random', 'target').
            x_values (dict): Statistics dict.
            r_values (dict): Statistics dict.
            ijk (int): Iteration index.
            plot_flag (bool): Whether to plot.
            plot_title (str): Plot title prefix.

        Returns:
            dict: The updated x_values.
        """
        labels = []
        X, Y = [], []
        
        # Map the attack mode string to the integer code that node_attack expects
        if attack_mode_str == "hybrid":
            attack_code = 2
        elif attack_mode_str == "random":
            attack_code = 1
        else:
            attack_code = 0
            
        print(f"\n[Iteration {ijk}] {plot_title} Simulation")
        
        # 1. Baseline: original topology + random controllers
        ori_random_centers = random_select_controllers(self.G, self.rate)
        self._process_method(self.G, ori_random_centers, attack_code, "Baseline", X, Y, labels, x_values, r_values)
        
        # 2. RCP: original topology + E-RCP
        ori_ECA_centers = RCP(self.G, self.rate, 1)
        self._process_method(self.G, ori_ECA_centers, attack_code, "RCP", X, Y, labels, x_values, r_values)
        
        # 3. Random deployment: randomly rewired (G1) + random controllers
        ran_random_centers = random_select_controllers(self.G1, self.rate)
        self._process_method(self.G1, ran_random_centers, attack_code, "随机部署", X, Y, labels, x_values, r_values)
        
        # 4. Hybrid metric: GA-optimized topology (G4) + random controllers
        ran_random_centers = random_select_controllers(self.G4, self.rate)
        self._process_method(self.G4, ran_random_centers, attack_code, "混合指标", X, Y, labels, x_values, r_values)
        
        # 5. RL-RCP (two-layer): bimodal topology (G3) + RL selection (main method of this paper)
        rl_centers = train_and_select(self.G3, self.controller_num)
        self._process_method(self.G3, rl_centers, attack_code, "双层构造", X, Y, labels, x_values, r_values)
        
        # 6. Bimodal + Random: bimodal topology (G3) + random selection (checks the topology)
        random_bimodal_centers = random_select_controllers(self.G3, self.rate)
        self._process_method(self.G3, random_bimodal_centers, attack_code, "双峰+随机", X, Y, labels, x_values, r_values)
        
        # 7. Random + RL: randomly rewired (G1) + RL selection (checks the RL algorithm)
        random_rl_centers = train_and_select(self.G1, self.controller_num)
        self._process_method(self.G1, random_rl_centers, attack_code, "随机+RL", X, Y, labels, x_values, r_values)
        
        # 8. GA + RL: GA-optimized (G4) + RL selection (checks the combination)
        ran_rl_centers = train_and_select(self.G4, self.controller_num)
        self._process_method(self.G4, ran_rl_centers, attack_code, "GA+RL", X, Y, labels, x_values, r_values)
        
        # 9. Onion+Ra: Onion-optimized (G5) + random deployment
        if self.G5 is not None:
            onion_random_centers = random_select_controllers(self.G5, self.rate)
            self._process_method(self.G5, onion_random_centers, attack_code, "Onion+Ra", X, Y, labels, x_values, r_values)

        # 10. Onion+RL: Onion-optimized (G5) + RL selection
        if self.G5 is not None:
            onion_rl_centers = train_and_select(self.G5, self.controller_num)
            self._process_method(self.G5, onion_rl_centers, attack_code, "Onion+RL", X, Y, labels, x_values, r_values)
 
        if plot_flag:
            plot_different_topo(len(X), X, Y, self.colors, self.linestyles, self.markers, labels, ijk, plot_title, self.dataset_name, attack_mode_str, self.experiment_id)
        return x_values
