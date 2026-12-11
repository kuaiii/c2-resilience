import csv
import os
import numpy as np

def save_x_values_to_csv(x_values, name, filename="x_values_results.csv"):
    """
    Save x_values data to a CSV file.

    Parameters:
        x_values (dict): x values at y=0 for each network type.
            Example:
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
        filename (str): output CSV file name, default "x_values_results.csv".
    """
    # Save in a fixed order for consistency
    fixed_order = ["Baseline", "RCP", "随机部署", "混合指标", "双层构造", "双峰+随机", "随机+RL", "GA+RL", "Onion+Ra", "Onion+RL"]
    
    # Keep only columns present in x_values, in the fixed order
    headers = [h for h in fixed_order if h in x_values]
    # Append any remaining columns (other methods)
    for k in x_values.keys():
        if k not in headers:
            headers.append(k)
    
    # Get the maximum length, since list lengths may differ
    max_length = 0
    if x_values:
        max_length = max(len(values) for values in x_values.values())
    
    # Build a 2-D list, aligning by column and padding short lists with ""
    rows = []
    for i in range(max_length):
        row = [x_values[header][i] if i < len(x_values[header]) else "" for header in headers]
        rows.append(row)
    
    # Make sure the results directory exists
    if not os.path.exists("results"):
        os.makedirs("results")

    path = os.path.join("results", name + "_" + filename)
    # Write the CSV file
    with open(path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        # Write the header row
        writer.writerow(headers)
        # Write the data rows
        writer.writerows(rows)
    
    print(f"x_values data saved to: {path}")


def save_statistics_to_csv(x_values, save_dir, filename="statistics.csv"):
    """
    Compute and save the mean and standard deviation to CSV.
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    path = os.path.join(save_dir, filename)
    
    headers = ["Method", "Mean", "Std"]
    rows = []
    
    # Use the same fixed order as the plot
    fixed_order = ["Baseline", "RCP", "随机部署", "混合指标", "双层构造", "双峰+随机", "随机+RL", "GA+RL", "Onion+Ra", "Onion+RL"]
    
    # Handle the methods in the fixed order
    for method in fixed_order:
        if method in x_values:
            values = x_values[method]
            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                rows.append([method, round(float(mean_val), 4), round(float(std_val), 4)])
            else:
                rows.append([method, "N/A", "N/A"])
                
    # Handle any other methods
    for method, values in x_values.items():
        if method not in fixed_order:
            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                rows.append([method, round(float(mean_val), 4), round(float(std_val), 4)])
            else:
                rows.append([method, "N/A", "N/A"])
            
    with open(path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)
        
    print(f"Statistics saved to: {path}")
