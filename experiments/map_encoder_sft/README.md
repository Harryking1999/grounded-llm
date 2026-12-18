# 地图接口、语言训练与评测

先查[项目状态](../../docs/PROJECT_STATUS_AND_TODO.md)确认批次。两条主线共用[冻结 V3 地图](configs/stage0_release_v3.json)，读取方式、任务划分和选点不同。

| 比较 | 配置与协议 | 结果 |
|---|---|---|
| 主实验一 · 6+2 直连 | [同排序与无排序各条件](configs/relation_parallel_20261112/README.md#six-task) · [数据和判分](../../docs/experiment_guide/01-crossatt.md) | [分批开发曲线和终测](results/six_task_sft.md) · [魔方首步](results/six_task_sft.md#cube-probe) |
| 主实验二 · 4+4 迁移 | [三阶段设计](THREE_STAGE_DESIGN.md) · [四参考](configs/main2_release_v3/matrix.json) · [随机图](configs/exercise_random.json) | [主结果](results/three_stage_report.md) · [分阶段证据](results/three_stage_evidence.md) · [随机图及固定接口换图](results/exercise_random.md) |
| 四任务纯文本 | [表 2a](../../docs/experiment_guide/02-transfer.md#open) · [执行训练](src/execution_sft.py) | [选点与终测](results/three_stage_evidence.md#12-月-9-日终测核对) · [Qwen3 格式诊断](results/qwen3_control_20261208.md) |
| 文字排序工具 | [单步训练和评测](src/text_tool_sft.py) · [逐回合协议](src/text_tool_protocol.py) | [工具和地图比较](../../docs/experiment_guide/03-maps-and-tools.md#tool) |

### 数据与身份校验

- [地图登记与题集绑定](src/release_data.py)核对发布版本、坐标系、距离和权重。旧任务图或预计算向量不能直接替换 V3。
- [六任务题单](src/six_task_data.py) · [按 V3 复核轨迹](src/release_trajectories.py) · [原题路径修复](src/release_teacher_repair.py) · [教师池与补题](src/release_teacher_pool.py)。37,500 条与 60,000 条的训练清单哈希见[六任务报告](results/six_task_sft.md)。
- 四参考组先核对[参考统计](src/release_exercise_profile.py)与[长度先验](src/release_exercise_lengths.py)，再查[密集增强](src/release_exercise_density.py)。随机图组另查[生成器](src/exercise_random.py)与[阶段编排](src/exercise_random_run.py)。实际验收、选点和恢复点见[交接记录](../../docs/EXPERIMENT_HANDOFF_20261217.md#jobs)。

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
| 执行训练与环境回放 | [execution_sft.py](src/execution_sft.py)、[执行格式](../../grounded_llm/tasks/execution_format.py) |
| 历史连续执行与题面／停止／关图对照 | [ranking_rollout.py](src/ranking_rollout.py)、[execution_factorial.py](src/execution_factorial.py) |

训练接口按阶段使用 [A/B 读出](../../grounded_llm/core/reader/map_heads.py)、[双向量写入](../../grounded_llm/core/reader/map_tokens.py)、[执行格式与裁判解析](../../grounded_llm/tasks/execution_format.py)和[公共 SFT 循环](../../grounded_llm/core/sft/training.py)。各条件共用数据结构，地图版本与候选编号由当批数据清单确定。

## 历史协议与结果

- [旧图各组的逐任务成绩](results/three_stage_evidence.md#历史结果) · [双向量架构与示例](results/two_vector_architecture.md)
- [八任务联合 SFT 与六任务配对 B](archive/joint_sft.md)
- [五任务关系读出与执行协议](archive/reader_conditions_20261112.md) · [五任务 Encoder 设计](archive/five_task_reader_design.md) · [早期三阶段方案](archive/THREE_STAGE_INITIAL.md)
- [原端到端设计](archive/DESIGN.md) · [原始结果](archive/results/report.md)
- [前 32 项诊断](configs/diagnostic48_20261111/README.md) · [真实地图读取](configs/unified_distance_20261112/README.md) · [新点集](configs/geometry_20261112/README.md)
