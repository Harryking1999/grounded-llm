# 主实验 1　六任务全参训练与两任务迁移

[返回总目录](README.md) · [跨架构共用的两个留出任务](02-transfer.md#blind)

**要回答的问题。** 在教师、题面、动作表和更新预算相同的条件下，真实地图能否使 1.5B 收敛更快、执行更准？把真实几何换成固定伪向量后，收益还剩多少？固定在六项任务上选出的 checkpoint，换用两项新任务自己的 Qmap 后再测迁移。通用语言能力另用语言题测量。

## 1. 先按教师和监督辨认批次

| 条件 | 矩阵或登记入口 | 比较边界 |
|---|---|---|
| V3 同排序真图、假图 | `crossatt_direct_real_ranked_15b`、`crossatt_direct_fake_ranked_15b` | 各 60,000 条，共用真图生成的排序标签。真图使用实际坐标，假图在训练与推理使用固定伪坐标 |
| 旧魔方图对照 | [独立展开配置与数据审计](../../experiments/map_encoder_sft/results/six_task_sft.md#六任务旧魔方图对照) | 60,000 条，替换魔方地图以及对应的 10,000 条教师轨迹 |
| 旧教师与 V3 无排序 | `crossatt_direct_real_15b`、`crossatt_direct_fake_15b`、`six_text_15b`、`six_text_3b`、`six_text_7b` | 各 37,500 条，依实际清单区分两代教师。现有假图和文本终测来自旧教师 |
| 未训练 Base 1.5B | Qwen2.5-1.5B-Instruct，`execution_sft.rollout` 的 `--base-config` | 仅文字评测，部分答卷不能当作完整终测。[已有答卷](../EXPERIMENT_HANDOFF_20261217.md#other) |

地图组把每槽 128 维投影到 256 维，再经逐槽残差 FFN；角色和编号形成键地址，状态内容提供值，Qwen 的隐藏状态提供查询。28 层均接 4×64 的门控 CrossAtt。门从零初始化，投影、地址嵌入、CrossAtt 和底座共同更新，用回答序列的交叉熵训练。同排序组的回答包含排序行。历史直连组实际更新 1,568,435,100 个参数。读 `build_memory_encoder`、`GatedMapCrossAttention` 和 `pseudo_timeline` 即可核对真图与假图的唯一配置差异。[矩阵与协议](../../experiments/map_encoder_sft/configs/relation_parallel_20261112/README.md) · [装配分支](../../grounded_llm/core/reader/build.py) · [注意力与门](../../grounded_llm/core/reader/fusion.py) · [假图替换](../../grounded_llm/core/reader/batching.py) · 历史实存权重核对（本地 `runs/main1_1130/audit_1203/direct_crossatt_verification.json`）

## 2. 从数据到最终一行成绩

1. **取训练轨迹。** 同排序组每任务 10,000 条，从 V3 双重认证的 6,250 条扩增。每回合重新编号，按冻结地图距离给出最多 10 个最近候选与 `current` 的顺序，保留并列，随后给出理由和动作。排序是模型要生成的监督目标。停止回合按原格式。旧教师组每任务 6,250 条，原过桥示范在计入当步时间后仅 21,035/27,979 步命中最低总成本。[清单和补题](../../experiments/map_encoder_sft/results/six_task_sft.md#原训练题库补齐) · [轨迹认证](../../experiments/map_encoder_sft/src/release_teacher_pool.py) · 旧教师核对见本地 `runs/main1_1130/audit_1203/teacher_agreement.json`。

2. **准备开发与终测。** 六项各 125 题做开发，共 750。独立 ID 共 1,250（前五项各 200、棋子原树 250），小 OOD 共 750（六项各 125，棋子改第二棵树），大 OOD 共 500（移车、算术各 250）。检查 `evaluation_map`、`map_checkpoint`、起终点和图／场景字段。组题入口会检查训练、开发、测试查询交集。[题集绑定与去重](../../experiments/map_encoder_sft/src/six_task_data.py) · 原始样例（本地 `runs/main1_1130/audit_1203/训练与评测样本.md`）
3. **训练。** 一个样本是一条完整轨迹，动作与后继同步重编号。有效 batch 为 4，同排序组每轮 15,000 次更新，无排序组每轮 9,375 次，最多 20 轮，峰值学习率 2e-5。直连组 `execution_format.task_only=true`，同排序组还设置 `distance_ranking=true`。检查 `demo`、`ExecutionRoutes` 和 `execution_sft.training` 可找到实际监督文本、历史地图和配置装配。[动作与监督](../../grounded_llm/tasks/execution_format.py) · [训练入口](../../experiments/map_encoder_sft/src/execution_sft.py) · [公共训练循环](../../grounded_llm/core/sft/training.py)
4. **比较收敛和选点。** 每轮在同一 750 题上记录按任务完成数和合计，横轴用更新步或等量轨迹曝光。达到同一完成数所需的步数可作效率比较；未到阈值保留为未达。每组按开发完成数选一个模型，同分取早，连续两轮无提高即停。论文中每个任务都取该组同一节点，注明实际已评节点。曲线和历史组的区别（本地 `runs/main1_1130/audit_1203/实验一直连CrossAtt纠正.md`）
5. **独立终测。** `rollout` 每步生成动作，环境更新状态，最多实际执行 32 步。主指标为到达目标且正确停止。逐任务同时给到达率、正确完成率、表外编号、每组计数／分母；附表可给真图首步与全程跟图率。六项 ID、六项小 OOD、两项大 OOD 分栏。两个大 OOD 保留题号供主实验二配对。[执行与裁判](../../experiments/map_encoder_sft/src/execution_sft.py) · 逐题行为统计（本地 `runs/main1_1130/six_action_analysis.py`）

## 3. 运行入口和已有成绩

从[矩阵](../../experiments/map_encoder_sft/configs/relation_parallel_20261112/matrix.json)展开上表对应条件，核对实际运行的 `expanded.json`、`dataset.json` 和地图登记。`execution_sft train` 读取编排好的轨迹与基座，`rollout` 使用固定题集、权重和当批裁判。旧教师的 `crossatt6_1202/` 与 028 的 `main1_v3_ranked60k_028_1209/` 保存不同实验，不能按模型尺寸直接合并。[训练与评测实现](../../experiments/map_encoder_sft/src/execution_sft.py) · [开发曲线和终测](../../experiments/map_encoder_sft/results/six_task_sft.md) · [配对 B 架构与八任务归档](../../experiments/map_encoder_sft/archive/joint_sft.md)

## 4. 通用语言保留与跨表对照（分析方案，未排期）

- **语言项。** 先固定轻量通用语言题集、评分、提示模板、解码预算和题号。每个尺寸用自己的未训练底座作参照，在同题比较全参训练后、三阶段模型挂载格式 LoRA、卸载 LoRA 的分数。评通用文字时记录是否提供地图 token。交付逐题得分、配对差值和样本数；冻结是可核对的训练事实，“零遗忘”仍需成绩。[冻结与 LoRA 装配](../../grounded_llm/core/sft/modeling.py)
- **跨表两项。** 将直连真图和严格 4+4 双向量模型固定在各自选定节点，用同一批移车和算术题，核对地图版本、动作编号、裁判与 32 步上限，分别填两项完成率。若地图或任务协议有差异，列出差异及同图复测位置。历史两项真实题已有对应关系，严格新版仍待产出。[题集来源](../../experiments/map_encoder_sft/src/six_task_data.py) · [4+4 协议](02-transfer.md)
