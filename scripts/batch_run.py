# -*- coding: utf-8 -*-
"""批量实验脚本：按预设任务列表依次调用 main.py。

用法：
    python scripts/batch_run.py            # 使用下方默认任务
    python scripts/batch_run.py --dry_run  # 只打印命令，不执行

任务列表在下方「实验任务配置」中定义，按论文实验需要自行增删。
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------- 实验任务配置 ----------------
REAL_DATASETS = ['GtsCe', 'Colt']               # data/ 下的 gml 名称
SYNTHETIC_NODES = [50, 100]                     # BA 合成网络节点数
ATTACK_MODES = ['random', 'target', 'hybrid']   # 攻击模式
BATCH_SIZE = 5                                  # 每个任务的重复仿真次数
# ----------------------------------------------


def run_experiment(dataset, attack, batch_size, synthetic=False, nodes=None, dry_run=False):
    cmd = [sys.executable, str(ROOT / 'main.py'),
           '--dataset', str(dataset),
           '--attack', str(attack),
           '--batch_size', str(batch_size)]
    if synthetic:
        cmd += ['--synthetic', '--nodes', str(nodes)]

    print(f"\n>>> {' '.join(cmd)}")
    if dry_run:
        return
    subprocess.run(cmd, cwd=ROOT, check=False)


def main():
    parser = argparse.ArgumentParser(description='批量运行韧性仿真实验')
    parser.add_argument('--dry_run', action='store_true', help='只打印命令，不实际运行')
    args = parser.parse_args()

    for dataset in REAL_DATASETS:
        for attack in ATTACK_MODES:
            run_experiment(dataset, attack, BATCH_SIZE, dry_run=args.dry_run)

    for nodes in SYNTHETIC_NODES:
        for attack in ATTACK_MODES:
            run_experiment(f'BA_{nodes}', attack, BATCH_SIZE,
                           synthetic=True, nodes=nodes, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
