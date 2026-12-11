# c2-resilience

《指挥控制系统韧性构建》（《指挥控制学报》2025，已录用）配套代码。

在统一仿真框架下对比不同「拓扑结构 × 控制器部署」组合，用韧性指标 R 衡量网络在随机 / 蓄意 / 混合攻击下的表现。

## 环境

Python 3.9+，依赖见 `requirements.txt`：

```bash
pip install -r requirements.txt
```

## 运行

```bash
# 真实拓扑，随机攻击，重复 5 次
python main.py --dataset GtsCe --attack random --batch_size 5

# BA 合成网络，100 个节点，蓄意攻击
python main.py --synthetic --nodes 100 --attack target --batch_size 5

# 批量实验（任务表在脚本顶部）
python scripts/batch_run.py
```

参数：`--dataset` 拓扑名 · `--attack` `random`/`target`/`hybrid` · `--batch_size` 重复次数 · `--rate` 控制器占比（默认 0.1）。

## 输出

- `results/<数据集>_<攻击>_x_values_results.csv`：网络崩溃时的失效比例
- `results/<数据集>_<攻击>_r_values_results.csv`：各方案 R 值
- `results/pictures/<数据集>/control/<攻击>/<实验ID>/`：对比曲线、统计 CSV

R 为「性能–失效比例」曲线下面积，取值 0~1，越接近 1 越韧。

## 目录

```text
main.py        入口
src/           拓扑、控制器部署、攻击仿真、指标、出图、训练
scripts/       批量实验与数据生成
docs/          使用手册、代码结构说明
models/        RL 预训练权重
data/ results/ 数据与输出（不入库）
```

详细参数与二次开发见 [`docs/使用手册.md`](docs/使用手册.md)。

## 许可

[MIT](LICENSE) © 2025 Yizhong Hu
