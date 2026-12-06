# 地图接口、语言训练与评测

| 比较 | 条件与实现 | 结果 |
|---|---|---|
| 主实验一 · 六任务全参 SFT | 直连真假图与三个尺寸纯文本。[六任务配置](configs/relation_parallel_20261112/README.md#six-task) · [训练与执行](src/execution_sft.py) | [开发曲线、独立终测与证据位置](results/six_task_sft.md) |
| 主实验二 · 冻结底座的双向量接口 | [三阶段设计](THREE_STAGE_DESIGN.md) · [训练范围](configs/relation_parallel_20261112/README.md#训练数据范围对照) | [旧图逐任务结果与选点](results/three_stage_report.md) · [架构与示例](results/two_vector_architecture.md) |
| 文字排序工具 | 单步输出排序中的动作编号，环境判断到达。[训练和评测](src/text_tool_sft.py) · [逐回合协议](src/text_tool_protocol.py) | [文字工具与地图对照](../../docs/experiment_guide/03-maps-and-tools.md#tool) |

新版地图交接、主实验二待定的留出范围和资源安排见[项目状态](../../docs/PROJECT_STATUS_AND_TODO.md)。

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

训练接口按阶段使用 [A/B 读出](../../grounded_llm/core/reader/map_heads.py)、[双向量写入](../../grounded_llm/core/reader/map_tokens.py)、[执行格式与裁判解析](../../grounded_llm/tasks/execution_format.py)和[公共 SFT 循环](../../grounded_llm/core/sft/training.py)。各条件共用数据结构，地图版本与候选编号由当批数据清单确定。

## 历史协议与结果

- [八任务联合 SFT 与六任务配对 B](archive/joint_sft.md)
- [五任务关系读出与执行协议](archive/reader_conditions_20261112.md) · [五任务 Encoder 设计](archive/five_task_reader_design.md) · [早期三阶段方案](archive/THREE_STAGE_INITIAL.md)
- [原端到端设计](archive/DESIGN.md) · [原始结果](archive/results/report.md)
- [前 32 项诊断](configs/diagnostic48_20261111/README.md) · [真实地图读取](configs/unified_distance_20261112/README.md) · [新点集](configs/geometry_20261112/README.md)
