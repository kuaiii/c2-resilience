# -*- coding: utf-8 -*-
"""Batch experiment script: call main.py for each task in a preset list.

Usage:
    python scripts/batch_run.py            # use the default tasks below
    python scripts/batch_run.py --dry_run  # only print the commands

The task list is defined in the "experiment task config" section below.
Add or remove entries as the experiments require.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------- Experiment task config ----------------
REAL_DATASETS = ['GtsCe', 'Colt']               # gml names under data/
SYNTHETIC_NODES = [50, 100]                     # node counts for the synthetic BA networks
ATTACK_MODES = ['random', 'target', 'hybrid']   # attack modes
BATCH_SIZE = 5                                  # repeat runs per task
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
    parser = argparse.ArgumentParser(description='run the resilience simulation experiments in batch')
    parser.add_argument('--dry_run', action='store_true', help='only print the commands, do not run them')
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
