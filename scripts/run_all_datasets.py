# -*- coding: utf-8 -*-
"""Run the targeted and random attack experiments on every gml file in data/testdata.

Usage:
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
    """Return all gml file names (without extension) in the directory, sorted."""
    if not data_dir.exists():
        print(f'Error: directory not found -> {data_dir}')
        return []
    return sorted(p.stem for p in data_dir.glob('*.gml'))


def run_simulation(dataset, attack_mode, batch_size):
    cmd = [sys.executable, str(ROOT / 'main.py'),
           '--dataset', dataset,
           '--attack', attack_mode,
           '--batch_size', str(batch_size)]

    print(f"\n[{time.strftime('%H:%M:%S')}] Start: dataset={dataset}, attack={attack_mode}, batch={batch_size}")
    print(f"Command: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, cwd=ROOT, check=True)
        print(f"[{time.strftime('%H:%M:%S')}] Done: {dataset} ({attack_mode})")
    except subprocess.CalledProcessError as e:
        print(f"[{time.strftime('%H:%M:%S')}] Failed: {dataset} ({attack_mode}): {e}")
        return False
    except KeyboardInterrupt:
        print('\nInterrupted by user.')
        return False
    return True


def main():
    datasets = get_datasets(DATA_DIR)
    if not datasets:
        print('No datasets found.')
        return

    print(f'Found {len(datasets)} datasets: {", ".join(datasets)}')

    total_tasks = len(datasets) * len(ATTACK_MODES)
    completed = 0
    start_time = time.time()

    for dataset in datasets:
        for attack in ATTACK_MODES:
            if not run_simulation(dataset, attack, BATCH_SIZE):
                print('Stopping.')
                return
            completed += 1
            print(f'Progress: {completed}/{total_tasks}')

    print(f"\nAll done in {(time.time() - start_time) / 60:.2f} minutes.")


if __name__ == '__main__':
    main()
