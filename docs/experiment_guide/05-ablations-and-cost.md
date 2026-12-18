# 分析 3　A/B 的各自作用与训练开销

[返回总目录](README.md) · [软概率与弱地图采样](03-maps-and-tools.md#sampling)

<a id="ablation"></a>

直连组的[首步开关图配对](../../experiments/map_encoder_sft/results/six_task_sft.md#cube-probe)关闭 CrossAtt 门控。下文的 A/B 干预针对双向量接口，两类干预涉及不同模块。

## 3.1 去掉一个向量后，还能读出什么

**要区分的两个问题。** 同一套学好的系统此刻依赖哪条通路，可以冻结模型后屏蔽一路。只提供一路时重新训练能达到什么水平，需要重新训练对应接口。附件把这项列为待细化；下面给出可审核的对照设计，已有的两类实验各归各表。

| 试验 | 固定什么、改变什么 | 已验证的结果 |
|---|---|---|
| 已用 A+B 训练，推理时置零 B | 同一批 100 道候选数超过 32 的积木题；保留 A、输入位置和已训练 LLM，用 hook 将 B 投影输出替换为零 | 前 32 项模型首项命中从 51 降至 1，平均找回数从 12.36 降至 5.48；专训首项模型从 80 降至 2。置零代码（本地 `runs/readout_20261122/first_ablation.py`） · [对照报告](../../experiments/map_encoder_sft/results/three_stage_report.md) |
| 阶段二从头只训 A 投影 | `a_only_input_first`，输入层写一次、首项监督，和相应 A+B 组对比。`MapTokenReader` 将 B 位置的向量置零 | A-only 在 ID／小 OOD／大 OOD 命中 1,907/1,995、593/625、613/750；匹配 A+B 组为 1,909、602、622。两种做法对首项的影响不同。[A-only 配置](../../experiments/map_encoder_sft/configs/relation_parallel_20261112/matrix.json) · [模型开关与权重兼容](../../grounded_llm/core/reader/map_tokens.py) · [结果](../../experiments/map_encoder_sft/results/three_stage_report.md) |
| 阶段一 A/B 分支独立读出 | 固定地图和 Encoder，以直接读出头评价 A 的最近动作、B 的合法集合与距离排序 | 已有算术首步等直接读出结果，和“只给 LLM 一个 B token”属于不同层次。[分支读出头](../../grounded_llm/core/reader/map_heads.py) · [直接读出实验](04-three-stages.md#encoder) |

**拟做的三组。**

1. 先固定共同版本（建议采用主实验二最终确认的严格 4+4），登记地图、Encoder、投影写入位置、动作表、样本顺序、推理协议和种子。Full＝A+B；Only A＝保留 A、屏蔽 B；Only B＝保留 B、屏蔽 A。若考察推理干预，三组用同一 checkpoint，屏蔽后保留相同 token 位置和说明文字。若考察学习能力，则为三组分别训练投影／格式 LoRA，匹配各段曝光和选点规则，单列参数差。若还要取消 A 的阶段一最近动作**监督**，须单独训练与标注，此项改变了编码器目标。[阶段一损失](../../grounded_llm/core/reader/map_heads.py) · [阶段二投影](../../grounded_llm/core/reader/map_tokens.py)
2. 先测到达、最近首项，再测次优／最差、两两关系、完整次序、候选距离差的线性读出、KL／Spearman。最后用相同弱图测 Pass@k、开放问答和真实八任务整题完成率。把原题与编号打乱后的等价题配对，写出每类题的正确数、总数和失败原因。只看首项会忽略 B 的训练目标。[排序评测](../../experiments/map_encoder_sft/src/sequence_ranking.py) · [关系问答](../../grounded_llm/tasks/map_relations.py) · [整题裁判](../../experiments/map_encoder_sft/src/execution_sft.py)
3. 对比 Full–Only A、Full–Only B 的逐题差异，分别回答“现有模型用到什么”和“给定通道后能学会什么”。已有 `a_only` 配置可复用。本次核对的 `MapTokenReader` 与矩阵没有对称的正式 B-only 条件；要补 B-only 加载／写入、匹配训练、统一多指标验收。在正式结果中明确每行属于临时屏蔽还是重新训练。

## 3.2 按模块统计训练开销

**账本要能回答两种成本。** 第一次覆盖八类任务要训练几张地图、接口和底座，各花多少？冻结已有接口后再加一张图，新增成本是多少？总表应保留按任务的行，再报共享成本与一次性合计。多张拓扑、不同采用权重和失败候选需要注明归属。

| 账目 | 一行对应什么 | 去哪里取数 |
|---|---|---|
| 阶段 0，各任务 Qmap | 任务、图／目标条件、实际 checkpoint、参数量、训练样本／转移、唯一状态对、训练 GPU·小时；另列贪心评测成绩 | [各任务选择记录入口](../../tasks/README.md) → [Qmap 编码器](../../grounded_llm/core/qmap/model.py) → 当批训练配置、日志及 [V3 清单](../../experiments/map_encoder_sft/configs/stage0_release_v3.json)（旧图见本地 `runs/main1_1130/audit_1203/map_registry.json`） |
| 共享 Encoder、A/B、投影、格式 LoRA | 按阶段分别记录可训练参数、冻结参数、样本单位、曝光与 GPU·小时，再记该接口供几项任务复用 | [分阶段矩阵](../../experiments/map_encoder_sft/configs/relation_parallel_20261112/matrix.json) · [训练范围](../../experiments/map_encoder_sft/src/training_scope.py) · [LoRA 与参数装配](../../grounded_llm/core/sft/modeling.py) |
| 各规模纯文本全参／LoRA | 模型版本、训练任务数、训练参数、完整轨迹数、有效监督 token、步数、GPU·小时、全八项及四盲测成绩 | [训练循环](../../grounded_llm/core/sft/training.py) · 六任务监督 token 统计示例（本地 `runs/main1_1130/audit_1203/exact_supervised_tokens.json`） |
| 端到端部署与推理 | 按题或按步采集地图编码、LLM 生成的 token、时延与硬件；另报地图／接口的存储和实际使用版本 | [推理执行](../../experiments/map_encoder_sft/src/execution_sft.py) · [按候选数比较带宽](03-maps-and-tools.md#sampling) |

**可复用的实测例。** 六任务直连 1.5B 中，底座 1,543,714,304、CrossAtt 24,403,484、投影及地址部分 317,312，共 1,568,435,100 个实际更新参数。该计数覆盖主实验一的一种模型，不能直接当成三阶段共享接口开销。旧教师无排序批次每轮 37,500 条，第 1 轮 assistant 监督 token 有 11,480,860 个。曝光条数、唯一轨迹、监督 token 三者计量不同。实存权重与组件计数（本地 `runs/main1_1130/audit_1203/direct_crossatt_verification.json`） · 监督 token 原始计数（本地 `runs/main1_1130/audit_1203/exact_supervised_tokens.json`）

新版 Stage 3 的 Qwen2.5 与 Qwen3 分别更新 18,464,768 和 17,432,576 个 LoRA 参数。[初始化与训练记录](../../experiments/map_encoder_sft/results/exercise_random.md#stage-2-终点与-stage-3-接续)

**汇总方法（待做）。** 从 checkpoint 的实际配置重建各阶段，按参数对象去重，统计参与更新的参数，并抽查训练记录中的梯度／冻结范围。按真实训练区间将“运行小时 × 使用卡数”相加，标设备型号；把等待开发、评测、重跑和数据准备分别列出。接口一次训练服务所有任务，在八任务总成本中只计一次；新任务成本单列其新图、数据生成与适配评测。缺少原始时间或调用账单就填“缺日志”，保留已知步数与计数。最后将各方法的成本与其**同一训练范围、同一 checkpoint 的**全八项／四盲测成绩并排。完整的分任务 Qmap GPU 时、4+4 成本和 Qwen3 对照仍待补。
