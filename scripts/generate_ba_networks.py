# -*- coding: utf-8 -*-
"""生成 BA 无标度网络 (Barabási–Albert) 测试数据，输出到 data/testdata/。

用法：
    python scripts/generate_ba_networks.py
"""
import networkx as nx
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / 'data' / 'testdata'
SIZES = [50, 100, 200, 500]
M = 3  # 每个新节点连接的边数


def generate_ba_network(n, m=M):
    """生成 n 个节点的 BA 无标度网络，边权默认 1.0。"""
    print(f'生成 BA 网络: N={n}, m={m} ...')
    G = nx.barabasi_albert_graph(n, m)
    for u, v in G.edges():
        G[u][v]['weight'] = 1.0
    return G


def save_gml(G, filename):
    try:
        nx.write_gml(G, str(filename))
        print(f'已保存: {filename}')
    except Exception as e:
        print(f'保存失败 {filename}: {e}')


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for n in SIZES:
        G = generate_ba_network(n)
        save_gml(G, OUTPUT_DIR / f'BA_{n}.gml')


if __name__ == '__main__':
    main()
