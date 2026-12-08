# 指挥控制系统韧性构建 —— 仿真代码

《指挥控制学报》(2025) 已录用论文的配套代码：**SDN / 指挥控制网络拓扑韧性评估与优化框架**。

框架在同一套仿真流程下对比多种「拓扑结构 × 控制器部署」组合，量化网络在随机攻击、蓄意攻击、混合攻击下的韧性（Robustness, R 值），用于验证本文提出的**双层拓扑构造 + 强化学习控制器部署**方法的有效性。

---

## 1. 目录结构

```text
code/
├── main.py                     # 【入口】单次实验：指定数据集 + 攻击模式，跑完整对比
├── requirements.txt            # 依赖清单
├── README.md                   # 本文件
│
├── src/                        # 核心代码包
│   ├── topology/               # 拓扑层：加载 / 生成 / 重构 / 优化
│   │   ├── generators.py       #   GML 加载、随机图 G1、BA 无标度图 G2
│   │   ├── reconstruction.py   #   双峰（双层）拓扑构造 G3
│   │   ├── optimization.py     #   遗传算法优化 G4、Onion 洋葱式优化 G5
│   ├── controller/             # 控制器层：部署策略
│   │   ├── strategies.py       #   K-Median / K-Center / GN / E-RCP 等启发式
│   │   ├── rl_optimizer.py     #   MLP 强化学习选点（RL-RCP）
│   │   ├── manager.py          #   仿真编排：10 种「拓扑×部署」方案对比
│   ├── simulation/
│   │   └── dismantling.py      # 攻击仿真：节点移除 + 控制器可达性判定
│   ├── analysis/
│   │   └── metrics.py          # 指标：覆盖率、加权效率、最大连通子图
│   ├── visualization/
│   │   ├── result_plotter.py   # 韧性曲线、统计柱状图
│   │   └── plots.py            # 拓扑结构绘制
│   ├── training/
│   │   └── offline_rl.py       # RL 智能体离线训练
│   └── utils/
│       └── io.py               # CSV 结果落盘
│
├── scripts/                    # 批量 / 工具脚本
│   ├── batch_run.py            # 按预设任务表批量跑实验
│   ├── run_all_datasets.py     # 遍历 data/testdata 下所有数据集
│   └── generate_ba_networks.py # 生成 BA 合成网络测试数据
│
├── data/                       # 输入数据（不上传，本地保留）
│   ├── raw/                    # 真实骨干网拓扑 GML（523 个）
│   ├── testdata/               # 论文实验实际使用的 9 个拓扑
│   └── processed/              # 中间处理数据（当前为空）
│
├── models/
│   └── rl_agent.pth            # RL 控制器部署的预训练权重
│
├── results/                    # 实验输出（曲线图、统计 CSV）
│   └── pictures/<数据集>/control/<攻击模式>/<实验ID>/
│
├── docs/                       # 文档
│   ├── 使用手册.md             # 环境、参数、操作、结果解读
│   ├── 代码结构说明.md         # 各模块职责与关键函数
│   └── controller_algorithms.md# 控制器部署算法流程说明
│
└── archive/                    # 归档：非论文主流程的历史代码（见 archive/README.md）
```

---

## 2. 环境准备

```bash
conda create -n sdn_resilience python=3.9
conda activate sdn_resilience
pip install -r requirements.txt
```

依赖：`networkx`、`numpy`、`pandas`、`matplotlib`、`scipy`、`torch`、`tqdm`、`seaborn`。
（仅跑主流程不训练 RL 时，`torch` 只在加载 `models/rl_agent.pth` 时被用到。）

---

## 3. 快速开始

```bash
# 单次实验：真实拓扑 + 随机攻击，重复 5 次取平均
python main.py --dataset GtsCe --attack random --batch_size 5

# 单次实验：BA 合成网络（100 节点）+ 蓄意攻击
python main.py --synthetic --nodes 100 --attack target --batch_size 5

# 批量实验：预设数据集 × 三种攻击模式
python scripts/batch_run.py

# 遍历 data/testdata 下全部数据集
python scripts/run_all_datasets.py
```

参数说明：

| 参数 | 说明 | 默认 |
| --- | --- | --- |
| `--dataset` | 拓扑名称，对应 `data/testdata/` 或 `data/raw/` 下的 `.gml` 文件名（不带后缀） | `GtsCe` |
| `--synthetic` | 使用 BA 无标度合成网络 | 关闭 |
| `--nodes` | 合成网络节点数（配合 `--synthetic`） | `100` |
| `--rate` | 控制器数量占节点总数的比例 | `0.1` |
| `--batch_size` | 重复仿真次数，结果取平均 | `1` |
| `--attack` | 攻击模式：`random` / `target` / `hybrid` | `random` |

> `main.py` 会自动切换到项目根目录执行，因此在任意路径下调用都可以；但数据路径以根目录为基准。

---

## 4. 对比方案（10 种）

仿真管理器 (`src/controller/manager.py`) 在每次仿真中并行评估以下方案：

| # | 方案名 | 拓扑 | 控制器部署 | 作用 |
| --- | --- | --- | --- | --- |
| 1 | Baseline | 原始拓扑 G | 随机 | 基准 |
| 2 | RCP | 原始拓扑 G | E-RCP（社区划分） | 部署策略基准 |
| 3 | 随机部署 | 随机重构 G1 | 随机 | 随机化基准 |
| 4 | 混合指标 | GA 优化 G4 | 随机 | 拓扑优化基准 |
| 5 | **双层构造** | 双峰拓扑 G3 | **RL 选点** | **本文方法** |
| 6 | 双峰+随机 | 双峰拓扑 G3 | 随机 | 消融：验证拓扑贡献 |
| 7 | 随机+RL | 随机重构 G1 | RL | 消融：验证 RL 贡献 |
| 8 | GA+RL | GA 优化 G4 | RL | 组合验证 |
| 9 | Onion+Ra | Onion 优化 G5 | 随机 | 对比：结构优化效果 |
| 10 | Onion+RL | Onion 优化 G5 | RL | 组合验证 |

拓扑编号：G 原始 / G1 随机重构 / G2 BA 无标度 / G3 双峰（双层）/ G4 GA 优化 / G5 Onion 优化。

---

## 5. 攻击与评价

**攻击流程**（`src/simulation/dismantling.py`）：

1. 按攻击模式选点：`random` 随机移除；`target` 优先移除度中心性最高的节点；`hybrid` 20% 蓄意 + 80% 随机。
2. 若被移除节点是控制器，该控制器即失效。
3. 级联失效判定：对每个连通分量检查是否含存活控制器，不含控制器的分量整体判定为功能失效并离线。
4. 记录当前性能（含控制器连通分量中的最大规模 / 总节点数）与横轴（累计失效比例），重复直至网络崩溃。

**韧性指标**：R 值 = 归一化性能曲线下的平均高度（越大越韧）；同时输出崩溃点（性能降到 0 时的累计失效比例，含被攻击节点与级联失效节点）。

---

## 6. 输出结果

```text
results/
├── <数据集>_<攻击模式>_x_values_results.csv   # 崩溃点
├── <数据集>_<攻击模式>_r_values_results.csv   # R 值
└── pictures/<数据集>/control/<攻击模式>/<实验ID>/
    ├── <方法名>.png        # 各方案韧性曲线
    ├── plot_avg.png        # 多轮平均曲线
    ├── statistics.csv      # 崩溃点统计
    └── r_statistics.csv    # R 值统计
```

同一数据集/攻击模式下重复运行会自动递增实验 ID，不会覆盖历史结果。

---

## 7. 复现论文图表的建议流程

```bash
python scripts/generate_ba_networks.py          # 1. 准备 BA 测试数据（已存在可跳过）
python main.py --dataset GtsCe --attack random --batch_size 10
python main.py --dataset GtsCe --attack target --batch_size 10
python main.py --dataset GtsCe --attack hybrid --batch_size 10
# 其余数据集（Chinanet / Cogentco / Colt / UsCarrier / BA_50~500）同理
```

各数据集 × 攻击模式的组合可直接用 `scripts/batch_run.py` 中的任务表批量执行。

---

## 8. 常见问题

- **中文乱码 / 方块**：`src/visualization/result_plotter.py` 顶部设置了字体，需系统安装 `SimHei` 或 `Arial Unicode MS`。
- **找不到数据集**：确认文件名与 `--dataset` 一致（不带 `.gml`），且位于 `data/testdata/` 或 `data/raw/`。
- **GA / Onion 优化耗时**：大拓扑（如 `Cogentco`、`UsCarrier`）单轮仿真需数分钟，属正常现象，可先用 `BA_50` 验证流程。
- **`archive/` 中的代码运行报错**：均为早期版本，依赖旧目录结构（`dataset/`、`final_test.py` 等），仅作留存，不参与论文实验。

---

## 9. 数据与归档

- **`data/`、`results/`、`models/` 中的权重以外内容均不纳入版本管理**：拓扑数据、实验图片与统计 CSV 体积较大，按需本地保留（见 `.gitignore`）。
- **`archive/`**：保存与论文最终结果无关的历史代码（早期独立脚本、调试脚本、旧版重复包），仅本地留存、不入库，不影响 `main.py` 与 `src/` 的任何功能。
- **`models/rl_agent.pth`**：RL 选点的预训练权重（约 55 KB），已入库以保证结果可复现；重新训练方式见 `docs/使用手册.md` §5.3。
