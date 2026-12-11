# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.pyplot import MultipleLocator
import seaborn as sns
from matplotlib import font_manager
import os
import numpy as np

# Chinese font candidates, tried in order; the first installed one is used.
_CJK_FONTS = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC',
              'Source Han Sans SC', 'WenQuanYi Zen Hei', 'Arial Unicode MS']
_CJK_FONT = None


def _setup_cjk_font():
    global _CJK_FONT
    # On Windows SimHei may be installed but not yet registered with matplotlib
    simhei = os.path.join(os.environ.get('WINDIR', 'C:/Windows'), 'Fonts', 'simhei.ttf')
    if os.path.exists(simhei):
        try:
            font_manager.fontManager.addfont(simhei)
        except Exception:
            pass
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in _CJK_FONTS:
        if name in available:
            _CJK_FONT = name
            break
    _apply_font()


def _apply_font():
    # seaborn resets font settings, so this is re-applied after each seaborn call
    if _CJK_FONT:
        plt.rcParams['font.sans-serif'] = [_CJK_FONT, 'DejaVu Sans']
    # Fix minus signs being drawn as boxes
    plt.rcParams['axes.unicode_minus'] = False


_setup_cjk_font()

def plot_line(x_ran, y_ran, x_tar, y_tar):
    """
    Plot a comparison line chart for two attack modes (random vs targeted).
    Used for a simple two-way comparison.

    Args:
        x_ran (list): X data under random attack (removed fraction).
        y_ran (list): Y data under random attack (GCC size).
        x_tar (list): X data under targeted attack.
        y_tar (list): Y data under targeted attack.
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
    Plot robustness curves for different topologies or deployment strategies.
    This is the function behind the core result figures.

    Args:
        nums (int): Number of curves to draw (one per strategy).
        X (list of lists): X data lists, one per strategy.
        Y (list of lists): Y data lists, one per strategy.
        colors (list): Colors used to tell the strategies apart.
        linestyles (list): Line styles.
        markers (list): Data point markers.
        labels (list): Legend labels.
        number (int): Current iteration number, used as a file name suffix.
        name (str): Figure/file name prefix.
        dataset_name (str): Dataset name.
        attack_mode (str): Attack mode name.
        experiment_id (int): Experiment ID.
    """
    # Set a default font first to avoid warnings before the Chinese font is set
    rcParams['font.family'] = 'sans-serif'
    
    # Use a seaborn style to make the plot look nicer
    sns.set_style("whitegrid", {
        'grid.linestyle': '--',
        'grid.alpha': 0.5,
        'axes.facecolor': '#f8f9fa'
    })
    sns.set_context("notebook", font_scale=1.2)
    _apply_font()
    
    fig, ax = plt.subplots()
    
    # Draw each curve
    for i in range(nums):
        ax.plot(X[i], Y[i],
                color=colors[i],
                linestyle=linestyles[i],
                marker=markers[i],
                label=labels[i])

    # Set the X axis major tick interval to 0.2
    x_major_locator = MultipleLocator(0.2)
    ax.xaxis.set_major_locator(x_major_locator)
    ax.set_xlim(0, 1)

    # Reuse the CJK font picked at import time for the axis labels
    font_prop = font_manager.FontProperties(family=[_CJK_FONT] if _CJK_FONT else None)

    ax.set_xlabel("移除节点比例 : f", fontproperties=font_prop)
    ax.set_ylabel("韧性能力", fontproperties=font_prop)
    
    ax.legend(prop=font_prop)

    # Build the save path
    save_dir = os.path.join('results', 'pictures', dataset_name, 'control', attack_mode, str(experiment_id))
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    save_path = os.path.join(save_dir, name + str(number) + '.png')
    
    # Save the figure: dpi=300 for sharpness, bbox_inches='tight' trims blank space
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_curve(x_values, dataset_name, attack_mode, experiment_id):
    """
    Plot a bar chart of the collapse point (removed fraction) for each strategy.
    Writes "plot_avg.png".

    Args:
        x_values (dict): Collapse point data for each strategy.
            key: strategy name
            value: list of collapse points (results of several runs)
        dataset_name (str): Dataset name.
        attack_mode (str): Attack mode.
        experiment_id (int): Experiment ID.
    """
    font = font_manager.FontProperties(family=[_CJK_FONT] if _CJK_FONT else None)
    _apply_font()
        
    sns.set_style("whitegrid", {
        'grid.linestyle': '--',
        'grid.alpha': 0.5,
        'axes.facecolor': '#f8f9fa'
    })
    
    # Ten colors and markers, one per compared scheme
    # The color codes use a soft palette
    # Added Onion+Ra: #BCBD22 (olive), Onion+RL: #17BECF (cyan)
    colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B3', '#CCB974', '#64B5CD', '#8C8C8C', '#E377C2', '#BCBD22', '#17BECF']
    markers = ['o', 's', '^', '*', 'x', '+', '*', 'x', 'p', 'h']
    
    # Fixed display order so the bars follow a logical order
    labels = ["Baseline", "RCP", "随机部署", "混合指标", "双层构造", "双峰+随机", "随机+RL", "GA+RL", "Onion+Ra", "Onion+RL"]
    
    # Collect only the strategies actually present in x_values
    xvalues_list = []
    valid_labels = []
    valid_colors = []
    valid_markers = []
    
    for i, label in enumerate(labels):
        if label in x_values:
            xvalues_list.append(x_values[label])
            valid_labels.append(label)
            # Guard against an out-of-range index
            if i < len(colors):
                valid_colors.append(colors[i])
                valid_markers.append(markers[i])
            else:
                # Past the predefined colors, use black
                valid_colors.append('#000000')
                valid_markers.append('o')
    
    # Canvas size; widened to fit 10 bars
    plt.figure(figsize=(20, 6)) 
    
    x_pos = np.arange(len(valid_labels))
    # Compute mean and standard deviation
    means = [np.mean(values) for values in xvalues_list]
    stds = [np.std(values) for values in xvalues_list]
    
    # Draw the bars with error bars (yerr)
    bars = plt.bar(x_pos, means, yerr=stds, 
                  capsize=5, 
                  alpha=0.8, 
                  color=valid_colors,
                  ecolor='black', 
                  width=0.6)
    
    # Print each value above its bar
    for i, bar in enumerate(bars):
        height = means[i]
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom')
    
    # Scatter plot showing each run's result
    for i, values in enumerate(xvalues_list):
        # Add slight jitter to keep points from overlapping
        x_scatter = np.random.normal(x_pos[i], 0.04, size=len(values))
        plt.scatter(x_scatter, values, 
                   alpha=0.4,
                   color=valid_colors[i],
                   marker=valid_markers[i],
                   s=30)

    # Set the axis labels and tick labels
    plt.xlabel("部署策略", fontsize=12, fontproperties=font)
    plt.ylabel("网络被完全分解时移除节点比例(%)", fontsize=12, fontproperties=font)
    plt.xticks(x_pos, valid_labels, fontproperties=font)
    plt.grid(True, axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    # Save the result
    save_dir = os.path.join('results', 'pictures', dataset_name, 'control', attack_mode, str(experiment_id))
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    save_path = os.path.join(save_dir, 'plot_avg.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
