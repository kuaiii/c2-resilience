# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.pyplot import MultipleLocator
import seaborn as sns
from matplotlib import font_manager
import os
import numpy as np

# 设置中文字体
# 尝试查找系统中的中文字体文件（如 SimHei），如果找到则加载，否则回退到备用字体列表。
# 这是为了解决 Matplotlib 在默认情况下无法显示中文字符的问题。
try:
    font_path = 'C:/Windows/Fonts/simhei.ttf' 
    if os.path.exists(font_path):
        font_manager.fontManager.addfont(font_path)
        plt.rcParams['font.sans-serif'] = ['SimHei'] 
    else:
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Microsoft YaHei', 'SimHei', 'sans-serif']
except:
    pass
    
# 解决负号显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False

def plot_line(x_ran, y_ran, x_tar, y_tar):
    """
    绘制两种攻击模式（随机攻击 vs 定向攻击）下的对比折线图。
    主要用于简单的二元对比展示。

    Args:
        x_ran (list): 随机攻击下的 X 轴数据（移除比例）。
        y_ran (list): 随机攻击下的 Y 轴数据（GCC 大小）。
        x_tar (list): 定向攻击下的 X 轴数据。
        y_tar (list): 定向攻击下的 Y 轴数据。
    """
    plt.figure()
    plt.plot(x_ran, y_ran, marker='.', color='#1f77b4', linestyle='-', label='Random')
    plt.plot(x_tar, y_tar, marker='<', color='#ff7f0e', linestyle='--', label='Target')
    rcParams['font.family'] = 'sans-serif'
    rcParams['font.sans-serif'] = ['Arial']
    rcParams['axes.unicode_minus'] = False
    plt.xlabel("Proportion of Removed Nodes : f")
    plt.ylabel("Proportion of the Giant Connected Component")
    plt.legend()
    plt.show()

def plot_different_topo(nums, X, Y, colors, linestyles, markers, labels, number, name, dataset_name, attack_mode, experiment_id):
    """
    绘制不同拓扑或部署策略下的鲁棒性对比折线图。
    这是生成 "攻击0.png" 等核心结果图的函数。

    Args:
        nums (int): 需要绘制的曲线数量（对应不同的策略）。
        X (list of lists): 每个策略对应的 X 轴数据列表集合。
        Y (list of lists): 每个策略对应的 Y 轴数据列表集合。
        colors (list): 颜色列表，用于区分不同策略。
        linestyles (list): 线型列表。
        markers (list): 数据点标记列表。
        labels (list): 图例标签列表。
        number (int): 当前迭代编号，用于文件名后缀。
        name (str): 图表标题/文件名前缀（如 "定向攻击"）。
        dataset_name (str): 数据集名称。
        attack_mode (str): 攻击模式名称。
        experiment_id (int): 实验 ID。
    """
    # 临时设置默认字体以避免在设置特定中文字体前的警告
    rcParams['font.family'] = 'sans-serif'
    
    # 使用 seaborn 设置绘图风格，使其更加美观
    sns.set_style("whitegrid", {
        'grid.linestyle': '--',
        'grid.alpha': 0.5,
        'axes.facecolor': '#f8f9fa'
    })
    sns.set_context("notebook", font_scale=1.2)
    
    fig, ax = plt.subplots()
    
    # 循环绘制每一条曲线
    for i in range(nums):
        ax.plot(X[i], Y[i],
                color=colors[i],
                linestyle=linestyles[i],
                marker=markers[i],
                label=labels[i])

    # 设置 X 轴主刻度间隔为 0.2
    x_major_locator = MultipleLocator(0.2)
    ax.xaxis.set_major_locator(x_major_locator)
    ax.set_xlim(0, 1)

    # 尝试加载中文字体属性对象，用于坐标轴标签
    font_prop = None
    try:
        from matplotlib.font_manager import FontProperties
        font_prop = FontProperties(family='SimHei')
    except:
        pass

    ax.set_xlabel("移除节点比例 : f", fontproperties=font_prop)
    ax.set_ylabel("韧性能力", fontproperties=font_prop)
    
    # 设置图例，尝试使用中文字体
    try:
        ax.legend(prop=font_prop)
    except:
        ax.legend()

    # 构建保存路径
    save_dir = os.path.join('results', 'pictures', dataset_name, 'control', attack_mode, str(experiment_id))
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    save_path = os.path.join(save_dir, name + str(number) + '.png')
    
    # 保存图片，dpi=300 保证清晰度，bbox_inches='tight' 裁剪多余空白
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def find(x_values):
    """
    辅助函数，直接返回输入值。
    (目前看来是冗余函数，保留以兼容可能的外部调用)
    """
    return x_values

def plot_curve(x_values, dataset_name, attack_mode, experiment_id):
    """
    绘制不同策略下网络完全崩溃点（移除节点比例）的柱状图。
    生成 "plot_avg.png"。

    Args:
        x_values (dict): 包含各策略崩溃点数据的字典。
            key: 策略名称
            value: 崩溃点列表（多次实验的结果）
        dataset_name (str): 数据集名称。
        attack_mode (str): 攻击模式。
        experiment_id (int): 实验 ID。
    """
    from matplotlib.font_manager import FontProperties
    try:
        font = FontProperties(family='SimHei')
    except:
        font = None
        
    sns.set_style("whitegrid", {
        'grid.linestyle': '--',
        'grid.alpha': 0.5,
        'axes.facecolor': '#f8f9fa'
    })
    
    # 定义 10 种颜色和标记，对应 10 种对比方案
    # 颜色代码采用了柔和的配色方案
    # 新增 Onion+Ra: #BCBD22 (Olive), Onion+RL: #17BECF (Cyan)
    colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B3', '#CCB974', '#64B5CD', '#8C8C8C', '#E377C2', '#BCBD22', '#17BECF']
    markers = ['o', 's', '^', '*', 'x', '+', '*', 'x', 'p', 'h']
    
    # 定义标准的显示顺序，确保柱状图按逻辑排列
    labels = ["Baseline", "RCP", "随机部署", "混合指标", "双层构造", "双峰+随机", "随机+RL", "GA+RL", "Onion+Ra", "Onion+RL"]
    
    # 根据 x_values 中实际存在的数据提取绘图所需信息
    xvalues_list = []
    valid_labels = []
    valid_colors = []
    valid_markers = []
    
    for i, label in enumerate(labels):
        if label in x_values:
            xvalues_list.append(x_values[label])
            valid_labels.append(label)
            # 确保索引不越界（防御性编程）
            if i < len(colors):
                valid_colors.append(colors[i])
                valid_markers.append(markers[i])
            else:
                # 如果超出预定义颜色，使用默认黑色
                valid_colors.append('#000000')
                valid_markers.append('o')
    
    # 设置画布大小，宽度增加以容纳 10 个柱子
    plt.figure(figsize=(20, 6)) 
    
    x_pos = np.arange(len(valid_labels))
    # 计算均值和标准差
    means = [np.mean(values) for values in xvalues_list]
    stds = [np.std(values) for values in xvalues_list]
    
    # 绘制柱状图，带有误差棒 (yerr)
    bars = plt.bar(x_pos, means, yerr=stds, 
                  capsize=5, 
                  alpha=0.8, 
                  color=valid_colors,
                  ecolor='black', 
                  width=0.6)
    
    # 在柱子上方标注具体数值
    for i, bar in enumerate(bars):
        height = means[i]
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom')
    
    # 绘制散点图，显示每次实验的具体分布情况
    for i, values in enumerate(xvalues_list):
        # 添加轻微的随机抖动 (jitter) 防止点重叠
        x_scatter = np.random.normal(x_pos[i], 0.04, size=len(values))
        plt.scatter(x_scatter, values, 
                   alpha=0.4,
                   color=valid_colors[i],
                   marker=valid_markers[i],
                   s=30)

    # 设置标签和标题
    plt.xlabel("部署策略", fontsize=12, fontproperties=font)
    plt.ylabel("网络被完全分解时移除节点比例(%)", fontsize=12, fontproperties=font)
    plt.xticks(x_pos, valid_labels, fontproperties=font)
    plt.grid(True, axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    # 保存结果
    save_dir = os.path.join('results', 'pictures', dataset_name, 'control', attack_mode, str(experiment_id))
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    save_path = os.path.join(save_dir, 'plot_avg.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
