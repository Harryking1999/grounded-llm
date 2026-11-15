# 地图编码器与 LLM 读取

当前主线分开训练和评价两件事：Encoder 保留地图关系，LLM 读取这些关系并用于行动。环境提供真实状态和合法候选，候选向量与动作编号始终对应。

| 内容 | 入口 |
|---|---|
| 当前设计、监督与比较逻辑 | [分阶段设计](THREE_STAGE_DESIGN.md) |
| 正式实验条件与参数 | [五任务关系读取与阶段二对照](configs/relation_parallel_20261112/README.md) |
| 拟合、泛化、多候选读取与连续执行结果 | [实验报告](results/three_stage_report.md) |
| 进度与工作顺序 | [项目状态](../../docs/PROJECT_STATUS_AND_TODO.md) |
| 地图本身的质量与适用范围 | [Qmap 结果](../../tasks/QMAP_INVENTORY.md) |

## 当前保留的条件

阶段一比较原结构 A 与逐坐标共享结构 B，采用本批五任务对称 L∞ 地图；配对、共同编码使用相同数据和坐标增强。四组 B 已完成，原结构 A 的终点比较待补。

阶段二六组比较只选首位、两项比较和前 32 项输出，继承的是旧阶段一 Encoder 和匹配地图。当前阶段一的 B 尚未接入本批训练。原排序模型的连续执行对照也使用旧权重。另有 Qmap 先筛出最近 32 候选的补充组，尚无固定评测结果，见[配置说明](configs/relation_parallel_20261112/README.md)。

早期真实地图／新点集诊断、前 32 项四组与当前六组是不同实验批次。复现时从各自配置和数据清单进入，不混用地图、Encoder 或训练预算。

## 实现入口

| 功能 | 现有实现 |
|---|---|
| 配对／共同 Encoder、逐坐标共享结构 | [contextual.py](../../grounded_llm/core/reader/contextual.py) |
| cross-attention 与模型装配 | [fusion.py](../../grounded_llm/core/reader/fusion.py)、[modeling.py](../../grounded_llm/core/sft/modeling.py) |
| 阶段一训练与关系读出 | [three_stage.py](src/three_stage.py)、[stage1_long.py](src/stage1_long.py) |
| 统一地图数据与固定关系准备 | [prepare_unified.py](src/prepare_unified.py)、[prepare_parallel.py](src/prepare_parallel.py)、[任务层加载](../../grounded_llm/tasks/unified_relations.py) |
| 坐标变换与关系泛化评测 | [coordinate_evaluation.py](src/coordinate_evaluation.py)、[expand_parallel_evaluation.py](src/expand_parallel_evaluation.py) |
| 真实轨迹展开及序列数据 | [prepare_sequence_ranking.py](src/prepare_sequence_ranking.py)、[任务层答案](../../grounded_llm/tasks/sequence_ranking.py) |
| 阶段二训练、队列与评测 | [sequence_ranking.py](src/sequence_ranking.py)、[sequence_queue.py](src/sequence_queue.py)、[sequence_eval_worker.py](src/sequence_eval_worker.py) |
| 连续执行与题面／停止／关图对照 | [ranking_rollout.py](src/ranking_rollout.py)、[execution_factorial.py](src/execution_factorial.py) |

数据变换由任务层提供，模型装配、组批与更新复用 `grounded_llm/core/sft/`。一次性跨机调度脚本与 PID 保存在 Git 外 runtime。

## 已结束的比较与复用条件

| 批次 | 材料 |
|---|---|
| 原端到端编码、全参／冻结、地址／内容比较 | [原设计](archive/DESIGN.md)、[原结果](archive/results/report.md)、[原数据配置](configs/five_task_50k.json) |
| 八组初始阶段一与完整列表排序 | [初始协议](archive/THREE_STAGE_INITIAL.md)；结果摘要仍在 `results/` |
| 前 32 项四组诊断 | [diagnostic48](configs/diagnostic48_20261111/README.md) |
| 真实地图与新点集诊断 | [真实地图](configs/unified_distance_20261112/README.md)、[新点集](configs/geometry_20261112/README.md) |

## 运行产物与恢复

当前批次使用 028 与 4090 各项目目录内的 `runs/relation_parallel_20261112/`。028 保存训练和完整恢复状态，4090 评测后回传答卷与指标。连接、存储根目录及历史归档位置只查[机器手册](../../DEVELOPMENT_MACHINES.md)。具体配置、输出目录和恢复点以 runtime 记录为准。
