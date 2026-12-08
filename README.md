# c2-resilience

指挥控制系统网络韧性构建 —— 论文配套代码（《指挥控制学报》2025，已录用）。

在统一的仿真框架下对比多种「拓扑结构 × 控制器部署」组合，量化网络在随机 / 蓄意 / 混合攻击下的韧性（R 值），验证**双层拓扑构造 + 强化学习控制器部署**方法的有效性。

## 结构

```text
├── main.py            # 入口：单次实验
├── src/
│   ├── topology/      # 拓扑加载、重构、GA / Onion 优化
│   ├── controller/    # E-RCP、K-Median、RL 选点、方案编排
│   ├── simulation/    # 攻击仿真与级联失效
│   ├── analysis/      # 韧性指标
│   ├── visualization/ # 曲线绘制
│   ├── training/      # RL 离线训练
│   └── utils/         # 结果落盘
├── scripts/           # 批量实验与数据生成
├── data/              # 拓扑数据（不入库）
├── models/            # RL 预训练权重
├── results/           # 实验输出（不入库）
└── docs/              # 使用手册、代码结构说明
```

## 安装

```bash
conda create -n sdn_resilience python=3.9
conda activate sdn_resilience
pip install -r requirements.txt
```

## 运行

```bash
# 真实拓扑，随机攻击，重复 5 次取平均
python main.py --dataset GtsCe --attack random --batch_size 5

# BA 合成网络，100 节点，蓄意攻击
python main.py --synthetic --nodes 100 --attack target --batch_size 5

# 批量实验（任务表在脚本顶部）
python scripts/batch_run.py
```

参数：`--dataset` 拓扑名 · `--attack` `random`/`target`/`hybrid` · `--batch_size` 重复次数 · `--rate` 控制器占比（默认 0.1）。

一次运行会同时完成 10 种方案的仿真与绘图。

## 输出

```text
results/
├── <数据集>_<攻击>_x_values_results.csv   # 崩溃点
├── <数据集>_<攻击>_r_values_results.csv   # R 值
└── pictures/<数据集>/control/<攻击>/<实验ID>/   # 曲线图与统计 CSV
```

R 值为「性能–失效比例」曲线下面积，越接近 1 越韧。

## 说明

- `data/`、`results/`、`archive/` 体积较大，仅本地保留，未纳入版本管理。
- `models/rl_agent.pth` 已入库，保证 RL 相关方案开箱可复现。
- 详细参数、结果解读、二次开发见 [`docs/使用手册.md`](docs/使用手册.md)；模块职责见 [`docs/代码结构说明.md`](docs/代码结构说明.md)。

## License

[MIT](LICENSE) © 2025 Liwei Huang

