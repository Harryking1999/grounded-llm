# 地图接入 LLM 与多任务 SFT

本实验提供地图／文字 SFT、四任务联合训练和 Flan 4／5／6 类比较，也为[地图编码实验](../map_encoder_sft/README.md)提供训练、评测与跨机传输入口。

## 研究比较与结果

| 比较 | 配置 | 结果 |
|---|---|---|
| Flan 4／5／6 类，各 50k 轨迹 | [flan_generalization_50k.json](configs/flan_generalization_50k.json) | [类别迁移](results/report.md#10-flan-456类多目标llm结果) |
| 四任务地图 1.5B、文字 3B／7B | [地图](configs/matrix.json#four_map)、[3B](configs/matrix.json#four_text_3b)、[7B](configs/matrix.json#four_text_7b) | [150K 重评测](results/report.md#7-flan-150k重评测冻结地图的同题贪心参照) |
| 稀疏 cross-attention | [flan_four_50k_sparse_crossatt.json](configs/matrix.json#four_sparse) | [同预算结果](results/report.md#8-稀疏cross-attention的同预算比较) |
| 旧积木同数据基线与 12 块清空 | [study.json](configs/study.json)及对应配置 | [历史结果](results/archive/blocks_sft.md)、[四组诊断](results/b2_four_controls.md) |

Flan 三档从同一基座独立训练，共用八类任务池和题集规则，各档 50,000 条轨迹、按训练大类均分；类别和小类划分以配置为准。旧实验完整协议与操作说明见[归档](archive/README.md)。现有结果和后续优先级见[项目状态](../../docs/PROJECT_STATUS_AND_TODO.md)。

## 代码归属

| 能力 | 入口 |
|---|---|
| 公共 SFT 编码、训练与模型 | [core/sft](../../grounded_llm/core/sft) |
| 地图槽位、投影与 cross-attention | [core/reader](../../grounded_llm/core/reader) |
| 任务数据变换与裁判 | [grounded_llm/tasks](../../grounded_llm/tasks) |
| 多任务准备与评测 | `src/multitask_prepare.py`、`src/multitask_evaluate.py` |
| 实验训练与分片队列 | [train.py](src/train.py)、[queue.py](src/queue.py)、[evaluation_queue.py](src/evaluation_queue.py)、[shard_pool.py](src/shard_pool.py) |
| 跨机传输与回传 | [bridge.py](src/bridge.py) |
| 同题地图参照与内容诊断 | [map_policy_reference.py](src/map_policy_reference.py)、[decision_audit.py](src/decision_audit.py) |

## 运行入口

```bash
python -m experiments.map_sft_baselines.src.prepare --config CONFIG --sources SOURCES --model-path MODEL --out DATA --workers WORKERS
python -m experiments.map_sft_baselines.src.queue train --config CONFIG --data DATA --model-path MODEL --root RUN
python -m experiments.map_sft_baselines.src.queue evaluate --config CONFIG --data EVAL_DATA --model-path MODEL --q-checkpoint Q --root EVAL_RUN
python -m experiments.map_sft_baselines.src.bridge --profile PRIVATE_RUNTIME_PROFILE
```

具体实验选择对应准备入口。机器连接见[开发机手册](../../DEVELOPMENT_MACHINES.md)；运行路径、进程、日志和缓存状态由 Git 外 runtime 维护。共享分片通过原子 claim 领取，已有 worker 由 `--resume-workers` 接管。
