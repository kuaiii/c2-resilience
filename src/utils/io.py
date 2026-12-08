import csv
import os
import numpy as np

def save_x_values_to_csv(x_values, name, filename="x_values_results.csv"):
    """
    将 x_values 数据保存到 CSV 文件。

    参数:
        x_values (dict): 包含每种网络类型对应的 y=0 时 x 值列表。
            例如：
            {
                "Baseline": [...],
                "RCP": [...],
                "随机部署": [...],
                "混合指标": [...],
                "双层构造": [...],
                "双峰+随机": [...],
                "随机+RL": [...],
                "GA+RL": [...],
                "Onion+Ra": [...],
                "Onion+RL": [...]
            }
        filename (str): 保存的 CSV 文件名，默认是 "x_values_results.csv"。
    """
    # 按照固定的顺序保存，确保一致性
    fixed_order = ["Baseline", "RCP", "随机部署", "混合指标", "双层构造", "双峰+随机", "随机+RL", "GA+RL", "Onion+Ra", "Onion+RL"]
    
    # 只保存存在于 x_values 中的列，但保持固定顺序
    headers = [h for h in fixed_order if h in x_values]
    # 添加剩余的列（如果有其他方法）
    for k in x_values.keys():
        if k not in headers:
            headers.append(k)
    
    # 获取数据的最大长度（因为可能某些列表长度不同）
    max_length = 0
    if x_values:
        max_length = max(len(values) for values in x_values.values())
    
    # 创建一个二维列表，按列对齐数据，不足的部分填充为空值
    rows = []
    for i in range(max_length):
        row = [x_values[header][i] if i < len(x_values[header]) else "" for header in headers]
        rows.append(row)
    
    # 确保 results 目录存在
    if not os.path.exists("results"):
        os.makedirs("results")

    path = os.path.join("results", name + "_" + filename)
    # 写入 CSV 文件
    with open(path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        # 写入表头
        writer.writerow(headers)
        # 写入数据
        writer.writerows(rows)
    
    print(f"x_values 数据已保存到文件: {path}")


def save_statistics_to_csv(x_values, save_dir, filename="statistics.csv"):
    """
    计算并保存平均值和标准差到 CSV。
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    path = os.path.join(save_dir, filename)
    
    headers = ["Method", "Mean", "Std"]
    rows = []
    
    # 同样使用固定顺序，确保与绘图一致
    fixed_order = ["Baseline", "RCP", "随机部署", "混合指标", "双层构造", "双峰+随机", "随机+RL", "GA+RL", "Onion+Ra", "Onion+RL"]
    
    # 处理固定顺序的方法
    for method in fixed_order:
        if method in x_values:
            values = x_values[method]
            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                rows.append([method, f"{mean_val:.4f}", f"{std_val:.4f}"])
            else:
                rows.append([method, "N/A", "N/A"])
                
    # 处理其他可能的方法
    for method, values in x_values.items():
        if method not in fixed_order:
            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                rows.append([method, f"{mean_val:.4f}", f"{std_val:.4f}"])
            else:
                rows.append([method, "N/A", "N/A"])
            
    with open(path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)
        
    print(f"统计数据已保存到文件: {path}")
