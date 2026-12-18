# 五类新任务 Qmap 实验工作区

本目录维护推箱子、移车出库、棋子交换、过桥和21／24点的独立地图实验。移车的长程与新布局、推箱子的连续完成和目标迁移仍有缺口。 各任务、小类及可用能力从[任务总览](../../tasks/README.md)阅读；本页只提供实验和实现入口。

## 分任务建图与原始验收

下表记录独立建图实验。12 月 6 日后的主实验用图查[V3 登记](../map_encoder_sft/configs/stage0_release_v3.json)及[任务总表](../../tasks/README.md)，推箱子未纳入。

| 任务 | 该批采用情况 | 结果与限制 | 权重和正式配置 |
|---|---|---|---|
| 推箱子 | 固定墙体仍未通过，无采用地图 | [报告](results/sokoban/report.md) | [selection](../../tasks/sokoban/Qmap/selection.json)／[接续配置](configs/sokoban/sokoban_fixed_wall_902_width_wide4.json) |
| 移车出库 | 原占格MLP限定选用；不覆盖可靠长程和新布局 | [报告](results/rush_hour/report.md) | [selection](../../tasks/rush_hour/Qmap/selection.json)／[配置](configs/rush_hour) |
| 棋子交换 | 两棵十顶点树分别验收。目标相对 L∞ 在固定题全部最短完成，全图仍有非最短路径 | [报告](results/token_swapping/report.md) | [selection](../../tasks/token_swapping/Qmap/selection.json)／[配置](configs/token_swapping) |
| 过桥 | 五人与六人分别采用，限定耗时分布 | [报告](results/bridge/report.md) | [selection](../../tasks/bridge/Qmap/selection.json)／[配置](configs/bridge) |
| 21／24点 | 1–10任取四数的有限域、后缀和配置内中间目标采用 | [报告](results/game24/report.md) | [selection](../../tasks/game24/Qmap/selection.json)／[配置](configs/game24) |

[五类结果摘要](results/report.md)汇总地图结论，各分任务报告维护关键比较。过桥和棋子交换已进入 Flan 训练／评测，移车和算术作为整类留出评测；LLM 结果见[多任务报告](../map_sft_baselines/results/report.md)与[当前编码器报告](../map_encoder_sft/results/three_stage_report.md)。

## 目录组织

| 位置 | 内容 |
|---|---|
| `configs/<task>/` | 采用地图及保留研究候选的训练和验收配置；移车另保留选题所需基础配置 |
| `configs/<task>/matrix.json` | 同批研究条件的共同参数、条件差异、实现与结果入口；棋子交换与算术已整理 |
| `results/<task>/report.md` | 各任务的结果与关键比较 |
| `results/<task>/*.json` | 报告直接引用的结果证据 |
| `results/shared/` | 跨任务划分、接口和性能检查 |
| `archive/configs/<task>/` | 已结束的采样、编码、损失、效率和速度对照配置 |
| `archive/results/<task>/` | 对应历史结果；首轮固定目标试验在`pilot/`下 |
| `src/`、`tests/` | 复用任务规则和公共Qmap的实验入口与检查 |
| Git外的`runs/`、`tmp/` | 数据、曝光、日志、完整断点与运行源码快照 |

当前地图及其配置从各任务selection进入，历史对照集中在[archive/](archive)。源码、数据和模型保留既有路径，连接与存储见[机器手册](../../DEVELOPMENT_MACHINES.md)。

## 运行与加载入口

移车历史接续保留原训练入口。复现既有条件时，从仓库根目录使用对应提交、配置及明确输出目录；先核对已有进程与产物，恢复使用包含优化器、采样及随机状态的完整`last.pt`。

```bash
python -m experiments.new_tasks_qmap.src.run --config CONFIG --out RUN_DIR --source-commit COMMIT --prepare-only
python -m experiments.new_tasks_qmap.src.run --config CONFIG --out RUN_DIR --source-commit COMMIT --device cuda:0 --resume
```

配置可能引用邻接运行的数据或初始化权重，复现时保留对应目录关系。只读推理从任务selection找到checkpoint，使用各任务的`MapReader`。

| 功能 | 实现入口 |
|---|---|
| 命令分流 | [run.py](src/run.py) |
| 完整状态对训练与数据 | [relations.py](src/relations.py)、[relation_data.py](src/relation_data.py) |
| 冻结评测与诊断 | [relation_evaluate.py](src/relation_evaluate.py)、[relation_diagnose.py](src/relation_diagnose.py) |
| 规则、特征及MapReader | [任务实现](../../grounded_llm/tasks) |
| 编码器、距离、排序与采样 | [公共Qmap](../../grounded_llm/core/qmap)、[方法说明](../../tasks/QMAP_METHOD.md) |

环境提供全部合法后继；单位成本任务比较预测剩余距离，过桥比较即时耗时加预测剩余成本。完整目标必须精确匹配。一般基本要求见[验收合同](configs/exact_pair_acceptance.json)，各任务额外的成本、效率或可达性条件以各自配置为准。
