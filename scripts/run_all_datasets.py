# -*- coding: utf-8 -*-
"""遍历 data/testdata 下所有 gml 数据，逐个跑「蓄意攻击 / 随机攻击」实验。

用法：
    python scripts/run_all_datasets.py
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data' / 'testdata'
BATCH_SIZE = 5
ATTACK_MODES = ['target', 'random']


def get_datasets(data_dir):
    """返回目录下所有 gml 文件名（不含扩展名），已排序。"""
    if not data_dir.exists():
        print(f'错误: 目录不存在 -> {data_dir}')
        return []
    return sorted(p.stem for p in data_dir.glob('*.gml'))


def run_simulation(dataset, attack_mode, batch_size):
    cmd = [sys.executable, str(ROOT / 'main.py'),
           '--dataset', dataset,
           '--attack', attack_mode,
           '--batch_size', str(batch_size)]

    print(f"\n[{time.strftime('%H:%M:%S')}] 开始: dataset={dataset}, attack={attack_mode}, batch={batch_size}")
    print(f"命令: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, cwd=ROOT, check=True)
        print(f"[{time.strftime('%H:%M:%S')}] 完成: {dataset} ({attack_mode})")
    except subprocess.CalledProcessError as e:
        print(f"[{time.strftime('%H:%M:%S')}] 失败: {dataset} ({attack_mode}): {e}")
        return False
    except KeyboardInterrupt:
        print('\n用户中断。')
        return False
    return True


def main():
    datasets = get_datasets(DATA_DIR)
    if not datasets:
        print('未找到数据集。')
        return

    print(f'共发现 {len(datasets)} 个数据集: {", ".join(datasets)}')

    total_tasks = len(datasets) * len(ATTACK_MODES)
    completed = 0
    start_time = time.time()

    for dataset in datasets:
        for attack in ATTACK_MODES:
            if not run_simulation(dataset, attack, BATCH_SIZE):
                print('停止执行。')
                return
            completed += 1
            print(f'进度: {completed}/{total_tasks}')

    print(f"\n全部完成，耗时 {(time.time() - start_time) / 60:.2f} 分钟。")


if __name__ == '__main__':
    main()
