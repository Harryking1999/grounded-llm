# 主实验 1　六任务全参训练与两任务迁移

[返回总目录](README.md) · [跨架构共用的两个留出任务](02-transfer.md#blind)

**要回答的问题。** 在教师、题面、动作表和更新预算相同的条件下，真实地图能否使 1.5B 收敛更快、执行更准？把真实几何换成固定伪向量后，收益还剩多少？固定在六项任务上选出的 checkpoint，换用两项新任务自己的 Qmap 后再测迁移。通用语言能力另用语言题测量。

## 1. 锁定六个比较条件

| 论文行 | 条件或实现 | 各组差异 |
|---|---|---|
| 未训练 Base 1.5B | Qwen2.5-1.5B-Instruct；`execution_sft.rollout` 支持 `--base-config` | 只评测。用相同任务文字、预算和动作解析记录底座起点。对应成套答卷待补 |
| 1.5B／3B／7B 纯文本全参 | `six_text_15b`、`six_text_3b`、`six_text_7b` | 任务文字、历史和合法动作表；训练全部 LLM 参数；同题测两项留出任务 |
| 1.5B 假地图全参 | `crossatt_direct_fake_15b` | 保留槽数、角色、候选 ID 和 mask，每个槽的坐标改成固定正弦值。训练、评测均用伪图 |
| 1.5B 真地图全参 | `crossatt_direct_real_15b` | 当前、目标和每个真实后继分别调用冻结的任务地图。终测时移车、算术都绑定对应真实 Qmap |

地图组把每槽 128 维投影到 256 维，再经逐槽残差 FFN；角色和编号形成键地址，状态内容提供值，Qwen 的隐藏状态提供查询。28 层均接 4×64 的门控 CrossAtt。门从零初始化，投影、地址嵌入、CrossAtt 和底座共同更新，仅用任务回答的交叉熵。正式地图组实际更新 1,568,435,100 个参数。读 `build_memory_encoder`、`GatedMapCrossAttention` 和 `pseudo_timeline` 即可核对真图与假图的唯一配置差异。[矩阵与协议](../../experiments/map_encoder_sft/configs/relation_parallel_20261112/README.md) · [装配分支](../../grounded_llm/core/reader/build.py) · [注意力与门](../../grounded_llm/core/reader/fusion.py) · [假图替换](../../grounded_llm/core/reader/batching.py) · 历史实存权重核对（本地 `runs/main1_1130/audit_1203/direct_crossatt_verification.json`）

## 2. 从数据到最终一行成绩

1. **取训练轨迹。** 从八任务共享轨迹中筛积木、二阶魔方、寻路、过桥、八数码、棋子交换，各 6,250 条，总 37,500 条。纯文本也用这批地图认证的教师示范。过桥教师每步都命中最小剩余距离，若加上当步时间，只有 21,035/27,979 步命中最低总成本。审查“教师最优”时先选对指标。[六任务筛选与计数](../../experiments/map_encoder_sft/src/six_task_data.py) · [轨迹认证](../../experiments/map_encoder_sft/src/certify_execution.py) · 逐任务教师核对（本地 `runs/main1_1130/audit_1203/teacher_agreement.json`）
2. **准备开发与终测。** 六项各 125 题做开发，共 750。独立 ID 共 1,250（前五项各 200、棋子原树 250），小 OOD 共 750（六项各 125，棋子改第二棵树），大 OOD 共 500（移车、算术各 250）。检查 `evaluation_map`、`map_checkpoint`、起终点和图／场景字段。组题入口会检查训练、开发、测试查询交集。[题集绑定与去重](../../experiments/map_encoder_sft/src/six_task_data.py) · 原始样例（本地 `runs/main1_1130/audit_1203/训练与评测样本.md`）
3. **训练。** 一个样本是一条完整轨迹，动作与后继同步重编号。五组有效 batch 均为 4，每轮 9,375 次更新，最多 20 轮，峰值学习率 2e-5。本组 `execution_format.task_only=true`。检查 `demo`、`ExecutionRoutes` 和 `execution_sft.training` 可找到实际监督文本、历史地图和配置装配。[动作与监督](../../grounded_llm/tasks/execution_format.py) · [训练入口](../../experiments/map_encoder_sft/src/execution_sft.py) · [公共训练循环](../../grounded_llm/core/sft/training.py)
4. **比较收敛和选点。** 每轮在同一 750 题上记录按任务完成数和合计，横轴用更新步或等量轨迹曝光。达到同一完成数所需的步数可作效率比较；未到阈值保留为未达。每组按开发完成数选一个模型，同分取早，连续两轮无提高即停。论文中每个任务都取该组同一节点，注明实际已评节点。曲线和历史组的区别（本地 `runs/main1_1130/audit_1203/实验一直连CrossAtt纠正.md`）
5. **独立终测。** `rollout` 每步生成动作，环境更新状态，最多实际执行 32 步。主指标为到达目标且正确停止。逐任务同时给到达率、正确完成率、表外编号、每组计数／分母；附表可给真图首步与全程跟图率。六项 ID、六项小 OOD、两项大 OOD 分栏。两个大 OOD 保留题号供主实验二配对。[执行与裁判](../../experiments/map_encoder_sft/src/execution_sft.py) · 逐题行为统计（本地 `runs/main1_1130/six_action_analysis.py`）

## 3. 运行入口和已有成绩

在项目根展开 `matrix.json#crossatt_direct_real_15b` 或同表其他条件。训练入口是 `python -m experiments.map_encoder_sft.src.execution_sft train`（条件、准备好的轨迹、基座、输出目录），评测入口是同模块 `rollout`（固定题集目录、checkpoint 或 base config、基座和输出目录）。六任务运行根在各执行机的 `runs/crossatt6_1202/`。运行时按条件分别找训练 checkpoint、对应步数的开发答卷及选点后的独立测试。检查设定只需看配置、样本和留存结果。[完整参数解析](../../experiments/map_encoder_sft/src/execution_sft.py) · 本机留存快照（本地 `runs/main1_1130/audit_1203/direct_crossatt_live.json`）

开发曲线、各条件终测完成数和逐题答卷位置见[六任务结果](../../experiments/map_encoder_sft/results/six_task_sft.md)。12 月 3 日第一轮的状态已由后续开发记录更新。`crossatt_real_15b` 与 `crossatt_fake_15b` 的配对 B 架构及八任务联合训练另见[历史组归档](../../experiments/map_encoder_sft/archive/joint_sft.md)。

## 4. 通用语言保留与跨表对照（待补）

- **语言项。** 先固定轻量通用语言题集、评分、提示模板、解码预算和题号。每个尺寸用自己的未训练底座作参照，在同题比较全参训练后、三阶段模型挂载格式 LoRA、卸载 LoRA 的分数。评通用文字时记录是否提供地图 token。交付逐题得分、配对差值和样本数；冻结是可核对的训练事实，“零遗忘”仍需成绩。[冻结与 LoRA 装配](../../grounded_llm/core/sft/modeling.py)
- **跨表两项。** 将直连真图和严格 4+4 双向量模型固定在各自选定节点，用同一批移车和算术题，核对地图版本、动作编号、裁判与 32 步上限，分别填两项完成率。若地图或任务协议有差异，列出差异及同图复测位置。历史两项真实题已有对应关系，严格新版仍待产出。[题集来源](../../experiments/map_encoder_sft/src/six_task_data.py) · [4+4 协议](02-transfer.md)
