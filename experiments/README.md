# 实验方法与代码索引

按论文表号查[实验协议](../docs/experiment_guide/README.md)，按交接时间查[有效决定与缺口](../docs/PROJECT_STATUS_AND_TODO.md)。复现先定位运行批次，再核对展开配置、数据清单和权重。

项目研究显式状态地图能否帮助语言模型选择动作并完成任务。任务地图（Qmap）把当前状态、目标和每个合法后继编码为向量。双向量 Encoder 从中提取 A、B 两个向量。A 表示是否到达以及哪个合法动作最近，B 表示合法编号集合及候选到目标的距离顺序。模型选择动作后，由任务环境执行并判断结果。[双向量结构图与输入示例](map_encoder_sft/results/two_vector_architecture.md)

## 主实验一 · 六任务训练、两任务留出

训练积木、魔方、寻路、过桥、八数码、棋子交换，留出移车和 21／24 点。按 750 道开发题选点，在 2,500 道独立题上检验到达与报停。

| 条件 | 数据与监督 | [矩阵](map_encoder_sft/configs/relation_parallel_20261112/matrix.json)条件名 |
|---|---|---|
| V3 直连真图、假图 | 同一批 60,000 条，均生成候选排序、理由与行动。假图替换输入坐标 | `crossatt_direct_real_ranked_15b`、`crossatt_direct_fake_ranked_15b` |
| 无排序直连组 | 每批 37,500 条。旧教师与 V3 修复教师的清单不同 | `crossatt_direct_real_15b`、`crossatt_direct_fake_15b` |
| 纯文本 1.5B、3B、7B | 任务文字、历史与合法动作表。现有终测出自旧教师批次 | `six_text_15b`、`six_text_3b`、`six_text_7b` |

[批次与裁判](map_encoder_sft/configs/relation_parallel_20261112/README.md#six-task) · [开发曲线、终测与旧魔方图对照](map_encoder_sft/results/six_task_sft.md) · [历史八任务联合 SFT](map_encoder_sft/archive/joint_sft.md)

## 主实验二 · 双向量接口与迁移

[四参考矩阵](map_encoder_sft/configs/main2_release_v3/matrix.json)固定积木、魔方、寻路和过桥。另四类从接口和文本组训练与选点中留出。四参考 Exercise2 与 [Exercise-Random](map_encoder_sft/configs/exercise_random.json) 各自使用合成数据训练和选点。真实示范的四任务文本组按 500 题选点。各组共用 1,375 题独立终测。[数据边界](../docs/experiment_guide/02-transfer.md#blind) · [三阶段设计](map_encoder_sft/THREE_STAGE_DESIGN.md) · [结果](map_encoder_sft/results/three_stage_report.md)

| 阶段 | 训练方法 | 评测问题 | 代码入口 |
|---|---|---|---|
| 一 · 编码地图关系 | 固定 Qmap，训练共享 Encoder、A/B 分支和读出头 | A 能否判断到达并给出最近合法动作？B 能否恢复合法编号集合与距离排序？ | [训练与直接读出](map_encoder_sft/src/three_stage.py) · [A/B 训练头](../grounded_llm/core/reader/map_heads.py) |
| 二 · 语言模型读图 | 冻结 Encoder 和 LLM，训练 A/B 投影，将向量写入提示中的两个位置 | 给定一个局面，LLM 生成的到达判断、首项或排序是否与标签一致？ | [训练与单步评测](map_encoder_sft/src/sequence_ranking.py) · [向量写入](../grounded_llm/core/reader/map_tokens.py) |
| 三 · 连续执行 | 冻结地图接口，在 LLM 上训练 LoRA。每一步用环境返回的新状态、动作表和地图继续生成 | 模型能否在 32 步内到达目标并正确停止？同时记录首次到达和实际成本 | [训练与 rollout](map_encoder_sft/src/execution_sft.py) · [动作解析与停止格式](../grounded_llm/tasks/execution_format.py) |

**历史训练范围对照。** 真实任务组从一个、三个、五个或七个任务取样。抽象练习组用合成图生成相同形式的状态、目标和合法候选，再在真实任务上评测。密集近邻组增加多个候选接近最优的局面。成对近邻组构造两幅图，使最近动作在两个候选之间互换。两组共用阶段二、三训练数据。[真实任务采样](map_encoder_sft/src/training_scope.py) · [七任务数据](map_encoder_sft/src/seven_scope.py) · [抽象图](../grounded_llm/tasks/exercise_graph.py) · [历史终测结果](map_encoder_sft/results/three_stage_evidence.md#历史结果)

**早期结构对照。** 阶段一比较共同或配对处理、是否加入逐坐标共享计算。阶段二用 cross-attention 比较全候选、仅两项、最近 32 项等输入，以及首项或整列输出。历史配置中的“配对 B”指一种 Encoder 结构。双向量实验中的 B 指其中一个输出向量。[结构与读取条件](map_encoder_sft/configs/relation_parallel_20261112/README.md) · [新点集](map_encoder_sft/configs/geometry_20261112/matrix.json) · [统一距离](map_encoder_sft/configs/unified_distance_20261112/matrix.json) · [排序诊断](map_encoder_sft/configs/diagnostic48_20261111/matrix.json)

## 各任务地图与文字基线

Qmap 按任务训练。环境生成合法后继，任务适配器提供距离或排序监督。评测时按地图距离选后继，再由环境检查目标、步数或成本。主实验从 `tasks/<任务>/Qmap/selection.json` 的 `main_experiments` 读取登记，核对 [V3 清单](map_encoder_sft/configs/stage0_release_v3.json)与当批注册表。下列建图报告各自对应原验收版本。[Qmap 方法](../tasks/QMAP_METHOD.md) · [采用权重与测评范围](../tasks/QMAP_INVENTORY.md)

| 实验 | 方法、配置与实现 | 结果 |
|---|---|---|
| 积木、寻路地图 | [积木](blocks_distance_map/README.md) · [寻路](path_qmap/README.md) | [12 块清空](blocks_distance_map/results/blocks12_joint_report.md) · [寻路](path_qmap/results/report.md) |
| 汉诺塔、二阶魔方、八数码地图 | [汉诺塔](hanoi_qmap/README.md) · [魔方](cube2_qmap/README.md) · [八数码](puzzle8_qmap/README.md) | [汉诺塔](hanoi_qmap/results/report.md) · [魔方](cube2_qmap/results/report.md) · [八数码](puzzle8_qmap/results/report.md) |
| 推箱子、移车、棋子交换、过桥、21／24 点地图 | [训练与任务适配](new_tasks_qmap/README.md) · [棋子交换矩阵](new_tasks_qmap/configs/token_swapping/matrix.json) · [算术矩阵](new_tasks_qmap/configs/game24/matrix.json) | [分任务结果](new_tasks_qmap/results/report.md) |
| 地图／文字 SFT 与 Flan 迁移 | 同批轨迹比较地图与文字输入。Flan 比较等预算下训练任务类别数。[方法](map_sft_baselines/README.md) · [矩阵](map_sft_baselines/configs/matrix.json) | [主比较](map_sft_baselines/results/report.md) · [小数据对照](map_sft_baselines/results/b2_four_controls.md) |
| 纯文字完整规划 | 模型根据文字题面生成计划，再由各任务裁判回放动作。[题集与评分](task_text_baselines/README.md) | [表 2b 同题对照](task_text_baselines/results/table2b_deepseek_pro_flash.md) · [历史预算](task_text_baselines/results/report.md) |

## 查找条件、实现与结果

每个组在 `matrix.json` 的 `base` 维护公共配置，`conditions` 存条件差异。派生条件用 `extends` 引用同组条件。例如六任务 `crossatt_direct_fake_ranked_15b` 继承同排序真图条件，仅覆写 `baselines.execution.real_map`。新增同批条件可沿用这个模板，并在组的 `entrypoint` 和 `results` 登记实现与报告。[完整实例](map_encoder_sft/configs/relation_parallel_20261112/matrix.json) · [配置解析](../grounded_llm/core/config.py)

```bash
python -m grounded_llm.core.config list experiments/map_encoder_sft/configs/relation_parallel_20261112/matrix.json
python -m grounded_llm.core.config show "experiments/map_encoder_sft/configs/relation_parallel_20261112/matrix.json#crossatt_direct_fake_ranked_15b"
```

`show` 只展开参数，加 `--out` 可向运行目录写入普通 JSON。复现时将当批展开配置与数据清单、冻结地图和选点记录配套使用。[机器连接与存储](../DEVELOPMENT_MACHINES.md)

### 沿用同一份实验模板

| 位置 | 新条件写什么 | 可直接参照 |
|---|---|---|
| `configs/matrix.json` | 在同组覆写与父条件不同的参数，用 `show` 核对展开值 | [六任务真假图的单项差异](map_encoder_sft/configs/relation_parallel_20261112/matrix.json) |
| `grounded_llm/tasks/` | 提供状态、合法后继、动作成本、目标判定，以及读取地图所需的任务上下文 | [完整状态图适配](../grounded_llm/tasks/state_graph_sft.py) · [读取登记地图](../grounded_llm/tasks/unified_relations.py) |
| `experiments/<实验>/src/` | 编排准备、训练和评测，调用公共组批与训练循环。提示归任务，结果归本实验 | [执行入口](map_encoder_sft/src/execution_sft.py) · [文字排序入口](map_encoder_sft/src/text_tool_sft.py) |
| `results/` | 在同一行写明条件、选定步、评测划分、判分口径、分子及分母；注明逐题答卷所在批次 | [六任务终测](map_encoder_sft/results/six_task_sft.md) |
| `tasks/<任务>/Qmap/selection.json` | 登记采用的地图及适用范围。不同拓扑和按验证选出的研究条件保留独立记录 | [棋子交换两棵树的登记](../tasks/token_swapping/Qmap/selection.json) |

## 先复用这些实现

| 要追踪的问题 | 从哪里看 |
|---|---|
| 合法动作从哪里来，重编号后是否仍指向同一后继？ | [环境转移与轨迹](../grounded_llm/tasks/state_graph_sft.py) → [`numbered_step`](../grounded_llm/core/reader/numbering.py) → [`ExecutionRoutes`、`demo`、`answer`](../grounded_llm/tasks/execution_format.py) |
| 地图距离如何转换为排序监督？ | [Qmap 模型与距离](../grounded_llm/core/qmap/model.py) → [任务关系](../grounded_llm/tasks/map_relations.py) → [统一距离](../grounded_llm/tasks/unified_relations.py) → [排序题](../grounded_llm/tasks/sequence_ranking.py) |
| 哪些参数参与更新？训练和恢复在哪里？ | [模型装配](../grounded_llm/core/sft/modeling.py) → [公共 SFT 训练](../grounded_llm/core/sft/training.py) |
| 如何从动作编号追到整题得分？ | [动作解析](../grounded_llm/tasks/execution_format.py) → [`rollout` 环境执行](map_encoder_sft/src/execution_sft.py) → 运行目录中的 `cases.jsonl`、`metrics.json` |

## 历史实验与仍在使用的依赖

| 研究问题 | 实验入口 |
|---|---|
| 早期端到端地图编码、冻结 LLM 读取与连续 token | [端到端地图编码](map_encoder_sft/archive/DESIGN.md) · [Flamingo 读取](flamingo_map_reader/README.md) · [积木状态接口](state_interface_pilot/README.md) |
| 文字 SFT、Q/V 接口与规模 | [早期文字 SFT](llm_task_sft/README.md) · [外部地图接口](external_map_interface/README.md) · [规模对照](cml_map_scaling/README.md) |
| 旧地图训练、规则与固定题集 | [拼图地图](puzzle_qmap/README.md) · [GCML 反例](gcml_counterexamples/README.md) · [寻路与积木](qwen_path_blocks/README.md) · [积木状态图](sol_dag_blocks/README.md) |
| 直接 API 的固定题对照 | [积木](gcml_direct_api_blocks/README.md) · [寻路](gcml_direct_api_path32/README.md) |
