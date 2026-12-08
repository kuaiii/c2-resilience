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
        初始化控制器管理器，用于管理不同拓扑结构和控制器部署策略的仿真实验。

        Args:
            all_G (dict): 包含所有待评估拓扑的字典，键为拓扑名称（如 'G', 'G1'），值为 networkx 图对象。
            rate (float): 控制器部署比例（例如 0.1 表示 10% 的节点作为控制器）。
            nodes_num (int): 网络中的总节点数。
            dataset_name (str): 数据集名称，用于结果保存路径。
            experiment_id (int): 实验 ID，用于结果保存路径的区分。
        """
        # 解包拓扑字典
        self.all_G = all_G
        self.G = all_G.get('G')    # 原始网络
        self.G1 = all_G.get('G1')  # 随机重构网络
        self.G2 = all_G.get('G2')  # 无标度重构网络 (预留)
        self.G3 = all_G.get('G3')  # 双峰网络 (Bimodal)
        self.G4 = all_G.get('G4')  # GA 优化后的网络
        self.G5 = all_G.get('G5')  # ONION 优化后的网络 (G5)
        
        self.rate = rate
        self.nodes_num = nodes_num
        self.dataset_name = dataset_name
        self.experiment_id = experiment_id
        
        # 统一计算控制器数量上限，确保所有方法使用相同的资源约束
        self.controller_num = ceil(nodes_num * rate)
        
        # 定义绘图用的颜色、线型和标记，扩展至 10 种以支持新增方法 (Onion+Ra, Onion+RL)
        # 新增颜色: #BCBD22 (Olive), #17BECF (Cyan)
        self.colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B3', '#CCB974', '#64B5CD', '#8C8C8C', '#E377C2', '#BCBD22', '#17BECF']
        self.linestyles = ['-', '--', '-.', ':', '-', '--', '-.', ':', '-', '--']
        self.markers = ['o', 's', '^', 'D', 'v', '+', '*', 'x', 'p', 'h']

    def run_simulation(self, mode, x_values, r_values, iteration_idx, plot_flag=True):
        """
        运行单次仿真实验，根据指定的攻击模式调用相应的处理流程。

        Args:
            mode (str): 攻击模式，可选值 'hybrid' (混合), 'random' (随机), 'target' (定向)。
            x_values (dict): 用于存储各方法在完全崩溃时的移除节点比例 (y=0 时的 x 值)。
            r_values (dict): 用于存储各方法的鲁棒性 R 值 (曲线下面积)。
            iteration_idx (int): 当前仿真的迭代轮次索引。
            plot_flag (bool): 是否生成绘图文件。

        Returns:
            dict: 更新后的 x_values 字典。
        """
        if mode == "hybrid":
            return self._run_specific_attack(mode, x_values, r_values, iteration_idx, plot_flag, "攻击")
        elif mode == "random":
            return self._run_specific_attack(mode, x_values, r_values, iteration_idx, plot_flag, "随机")
        else:
            return self._run_specific_attack(mode, x_values, r_values, iteration_idx, plot_flag, "定向攻击")

    def _process_method(self, G_target, centers, attack_mode, name, X, Y, labels, x_values, r_values):
        """
        处理单个部署策略的评估：执行攻击仿真、计算指标并记录数据。

        此方法是仿真的核心步骤，执行以下操作：
        1. 打印当前评估的方法名称和拓扑信息。
        2. 调用 node_attack 模拟节点移除过程。
        3. 计算鲁棒性指标 R 值（曲线下面积）。
        4. 将仿真结果（X轴：移除比例，Y轴：最大连通子图比例）存入列表以便绘图。
        5. 记录关键统计数据（崩溃点 x_zero 和 R 值）。

        Args:
            G_target (networkx.Graph): 待评估的目标网络拓扑。
            centers (list): 已选定的控制器节点列表。
            attack_mode (int): 攻击模式代码 (0: 定向, 1: 随机, 2: 混合)。
            name (str): 方法显示的名称 (如 "Baseline", "RCP")。
            X (list): 用于存储所有方法的 X 轴数据列表（用于绘图）。
            Y (list): 用于存储所有方法的 Y 轴数据列表（用于绘图）。
            labels (list): 用于存储图例标签的列表。
            x_values (dict): 全局统计字典，存储崩溃点数据。
            r_values (dict): 全局统计字典，存储 R 值数据。
        """
        # 1. 打印调试信息
        print(f"\n--- {name} ---")
        if G_target:
            print(f"Topology: Nodes={G_target.number_of_nodes()}, Edges={G_target.number_of_edges()}")
        print(f"Controllers: {len(centers)}")
        
        # 2. 执行节点攻击仿真
        # xy_res 包含每一步攻击后的 (GCC大小, 移除比例) 元组
        # x_zero 是网络完全崩溃（GCC=0）时的移除比例
        xy_res, x_zero = node_attack(G_target.copy(), self.nodes_num, centers.copy(), attack_mode)
        
        # 解包仿真结果
        x_res, y_res = [xx[1] for xx in xy_res], [xx[0] for xx in xy_res]
        
        # 3. 计算鲁棒性指标 R (Robustness)
        # 使用梯形法则计算曲线下的精确面积
        # x_res: 移除节点比例 (0 -> 1)
        # y_res: 剩余连通子图比例 (1 -> 0)
        # np.trapz(y, x) 计算 y 关于 x 的积分
        # 如果数据点足够密集且 x 轴跨度正确，这将给出准确的面积
        
        # 注意：如果网络提前崩溃（y降为0），x_res 可能不会到达 1.0
        # 这种情况下，剩余部分的面积确实为 0，trapz 计算是正确的
        if len(x_res) > 1:
            r_val = np.trapz(y_res, x_res)
        else:
            r_val = 0.0
            
        print(f"r_val: {r_val:.4f}")
        
        # 4. 存储绘图数据
        X.append(x_res)
        Y.append(y_res)
        labels.append(f"{name} (R={r_val:.4f})")
        
        # 5. 存储统计数据
        if name not in x_values: x_values[name] = []
        if name not in r_values: r_values[name] = []
            
        x_values[name].append(x_zero)
        r_values[name].append(r_val)

    def _run_specific_attack(self, attack_mode_str, x_values, r_values, ijk, plot_flag, plot_title):
        """
        执行特定攻击模式下的所有对比方案仿真。

        依次评估以下 10 种方案：
        1. Baseline: 原始拓扑 + 随机部署
        2. RCP: 原始拓扑 + E-RCP 部署
        3. 随机部署: 随机网络 (G1) + 随机部署
        4. 混合指标: GA 优化网络 (G4) + 随机部署
        5. 双层构造: 双峰网络 (G3) + RL 强化学习部署 (本文方法)
        6. 双峰+随机: 双峰网络 (G3) + 随机部署 (消融实验：验证拓扑贡献)
        7. 随机+RL: 随机网络 (G1) + RL 强化学习部署 (消融实验：验证 RL 贡献)
        8. GA+RL: GA 优化网络 (G4) + RL 强化学习部署 (组合验证)
        9. Onion+Ra: Onion 优化网络 (G5) + 随机部署 (对比实验：验证结构优化)
        10. Onion+RL: Onion 优化网络 (G5) + RL 强化学习部署 (组合验证)

        Args:
            attack_mode_str (str): 攻击模式字符串 ('hybrid', 'random', 'target')。
            x_values (dict): 统计数据字典。
            r_values (dict): 统计数据字典。
            ijk (int): 迭代轮次。
            plot_flag (bool): 是否绘图。
            plot_title (str): 图表标题前缀。

        Returns:
            dict: 更新后的 x_values。
        """
        labels = []
        X, Y = [], []
        
        # 将攻击模式字符串映射为整数代码，适配 node_attack 函数
        if attack_mode_str == "hybrid":
            attack_code = 2
        elif attack_mode_str == "random":
            attack_code = 1
        else:
            attack_code = 0
            
        print(f"\n[Iteration {ijk}] {plot_title} Simulation")
        
        # 1. Baseline: 原始拓扑 + 随机控制器
        ori_random_centers = random_select_controllers(self.G, self.rate)
        self._process_method(self.G, ori_random_centers, attack_code, "Baseline", X, Y, labels, x_values, r_values)
        
        # 2. RCP: 原始拓扑 + E-RCP
        ori_ECA_centers = RCP(self.G, self.rate, 1)
        self._process_method(self.G, ori_ECA_centers, attack_code, "RCP", X, Y, labels, x_values, r_values)
        
        # 3. 随机部署: 随机重构(G1) + 随机控制器
        ran_random_centers = random_select_controllers(self.G1, self.rate)
        self._process_method(self.G1, ran_random_centers, attack_code, "随机部署", X, Y, labels, x_values, r_values)
        
        # 4. 混合指标: GA优化拓扑(G4) + 随机控制器
        ran_random_centers = random_select_controllers(self.G4, self.rate)
        self._process_method(self.G4, ran_random_centers, attack_code, "混合指标", X, Y, labels, x_values, r_values)
        
        # 5. RL-RCP (双层构造): 双峰拓扑(G3) + RL选择 (本文核心方法)
        rl_centers = train_and_select(self.G3, self.controller_num)
        self._process_method(self.G3, rl_centers, attack_code, "双层构造", X, Y, labels, x_values, r_values)
        
        # 6. Bimodal + Random: 双峰拓扑(G3) + 随机选择 (验证拓扑结构的有效性)
        random_bimodal_centers = random_select_controllers(self.G3, self.rate)
        self._process_method(self.G3, random_bimodal_centers, attack_code, "双峰+随机", X, Y, labels, x_values, r_values)
        
        # 7. Random + RL (New Comparison): 随机重构(G1) + RL选择 (验证RL算法的有效性)
        random_rl_centers = train_and_select(self.G1, self.controller_num)
        self._process_method(self.G1, random_rl_centers, attack_code, "随机+RL", X, Y, labels, x_values, r_values)
        
        # 8. GA + RL (New Comparison): GA优化(G4) + RL选择 (验证组合效果)
        ran_rl_centers = train_and_select(self.G4, self.controller_num)
        self._process_method(self.G4, ran_rl_centers, attack_code, "GA+RL", X, Y, labels, x_values, r_values)
        
        # 9. Onion+Ra (Renamed): Onion优化(G5) + 随机部署
        if self.G5:
             onion_random_centers = random_select_controllers(self.G5, self.rate)
             self._process_method(self.G5, onion_random_centers, attack_code, "Onion+Ra", X, Y, labels, x_values, r_values)

        # 10. Onion+RL (New Comparison): Onion优化(G5) + RL选择
        if self.G5:
             onion_rl_centers = train_and_select(self.G5, self.controller_num)
             self._process_method(self.G5, onion_rl_centers, attack_code, "Onion+RL", X, Y, labels, x_values, r_values)
 
        if plot_flag:
            plot_different_topo(len(X), X, Y, self.colors, self.linestyles, self.markers, labels, ijk, plot_title, self.dataset_name, attack_mode_str, self.experiment_id)
        return x_values
