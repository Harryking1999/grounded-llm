# 主实验二 · 跨任务迁移与推理预算

[返回表号索引](README.md) · [分阶段读出](04-three-stages.md) · [结果与原件](../EXPERIMENT_HANDOFF_20261217.md#s02)

**要检验的是换任务后能否复用读图接口。** 先在合成练习上学会提取关系、回答和行动，选定权重后固定 Encoder、投影、语言底座与 LoRA。真实任务提供各自的环境和冻结地图。表 2a 比较逐步交互的模型，表 2b 另测一次生成完整计划的表现。

<a id="blind"></a>

## 1. 划分与信息边界

2026 年 12 月 6 日确定四参考、四留出，替代早期大纲中的迁移划分提议。[四参考矩阵](../../experiments/map_encoder_sft/configs/main2_release_v3/matrix.json) · [Stage 0 V3](../../experiments/map_encoder_sft/configs/stage0_release_v3.json)

| 真实任务 | 任务与题数 | 可用于什么 |
|---|---|---|
| 四参考，500 题 | 积木、二阶魔方、寻路、过桥各 125 | 文本训练与开发、四参考合成练习的几何来源。独立终测题另行冻结 |
| 四留出，875 题 | 八数码 125，棋子交换、移车、21／24 点各 250 | 各任务可有自己的 Qmap。接口和文本模型的训练、练习生成、选点、提示调试均留出这四类。移车与算术和主实验一共用题目 |

**四参考 Exercise2。** 基础图由四类任务的六张 V3 物理地图校准，使用候选数、几何和轨迹长度等信息。高分支增强与密集练习还从真实积木训练帧提取局部向量。Stage 1 保留 52% 密集图曝光，Stage 2、3 使用增强后的前一版合成数据。长轨迹配额沿用历史分档，补题在合成过桥、魔方训练图上完成。[统计来源](../../experiments/map_encoder_sft/src/release_exercise_profile.py) · [局部帧与生成入口](../../experiments/map_encoder_sft/src/release_exercise_density.py) · [实际输入分布](../../experiments/map_encoder_sft/results/three_stage_evidence.md#实际输入对照)

**Exercise-Random。** 按固定种子与抽象图先验构图，不读取真实地图统计或帧库。按整图划分训练、开发和测试。选模只使用合成数据，真实题只用于报告。两条路线都沿用相同的接口形式和阶段预算，候选数与轨迹分布有差异。[随机图配置](../../experiments/map_encoder_sft/configs/exercise_random.json) · [生成器](../../experiments/map_encoder_sft/src/exercise_random.py) · [实际覆盖](../../experiments/map_encoder_sft/results/exercise_random.md)

**历史结果的边界。** 旧 Exercise 参考五类真实地图统计，密集与成对版还用积木局部向量。真实题参与阶段一、二验收以及阶段三的 500 题开发选点。旧 Exercise2 完成 1,340/1,375，固定其第 2 轮权重换 V3 是换图诊断。新模型在历史 1,995 道单步题上的读出复评也只作诊断。不能把这些成绩填入新版留出终测。[历史选点](../../experiments/map_encoder_sft/results/three_stage_evidence.md#各组开发成绩与采用轮次) · [固定权重换图](../../experiments/map_encoder_sft/results/exercise_random.md#固定-v3-八任务终测)

<a id="open"></a>

## 2. 表 2a · 开源模型

| 条件 | 训练与选点 | 结果入口 |
|---|---|---|
| 四任务纯文本 LoRA／全参 | 40,000 条相异真实教师轨迹，每轮曝光 50,000 条。每 12,500 步在四任务 500 题上选点，同分取早，连续两轮未提高时早停 | [已完成的四组 Qwen2.5](../../experiments/map_encoder_sft/results/three_stage_evidence.md#12-月-9-日终测核对) · [Qwen3 模板诊断与修复](../../experiments/map_encoder_sft/results/qwen3_control_20261208.md) |
| 四参考与随机图接口 | 每条路线各有一个 Stage 1，分别对接 Qwen2.5-1.5B 与 Qwen3-1.7B。Stage 2 固定 Encoder 和语言底座只训投影，Stage 3 固定上游只训 LoRA | [三阶段结果](../../experiments/map_encoder_sft/results/three_stage_report.md) · [各组进度](../EXPERIMENT_HANDOFF_20261217.md#s05) |
| V3 地图贪心 | 环境列出后继，程序选地图首项，到达即停 | [按任务到达数](../../experiments/map_encoder_sft/results/exercise_random.md#固定-v3-八任务终测) |

接口 Stage 1 每轮 450,320 个源索引，20 轮共 562,900 步。Stage 2 每轮 1,284,672 个排序样本与 428,224 个到达样本，20 轮共 535,280 步。Stage 3 每轮 50,000 条合成轨迹，用各自 1,250 道合成开发题选点，上限 62,500 步。合成排序验收须同时列出可计分题数和候选分布。四参考与随机图的抽检难度不同。

矩阵登记的底座包括 Qwen2.5 的 1.5B、3B、7B 和 Qwen3 的 1.7B、4B、8B。矩阵给出参考范围与派生来源，实际训练还要看当批展开配置。`execution_sft.training` 按 `data.task_count` 和明确任务集合检查纯任务训练，未指定时沿用六任务检查。Qwen3 另核对训练与生成的空 thinking 块处理。[训练与执行](../../experiments/map_encoder_sft/src/execution_sft.py) · [聊天模板](../../grounded_llm/core/sft/text.py)

**如何报分。** 选点后在固定 V3 八任务共 1,375 题上最多执行 32 步。报告到达、正确报停和最优代价。逐任务给分子与分母，四参考、四留出、八任务宏平均分别按任务等权，按题合计另列。只收到部分答卷的组保留缺口。通用语言能力另需同底座配对评测。

<a id="budget"></a>

## 3. 表 2b · 完整计划与推理预算

12 月 10 日的最终范围如下。原五档是规划，40k、80k 和 GPT 暂缓，Pro 10k 已取消。低谷派发和合计 150 美元上限属于该批历史约束。配置和命令行中更高的预算选项不构成新请求授权。[决定沿革](../archive/DECISIONS_20261204_13.md) · [正式结果](../../experiments/task_text_baselines/results/table2b_deepseek_pro_flash.md)

| 模型 | 实际档位 | 题单 |
|---|---|---|
| [DeepSeek Flash](../../experiments/task_text_baselines/configs/table2b_deepseek_flash.json) | 5k、10k、20k | 每档完整 1,375 题，另按同一千个题号重算 |
| [DeepSeek Pro](../../experiments/task_text_baselines/configs/table2b_deepseek_pro.json) | 5k、20k | 每档 1,000 题。三类原 250 题的任务按子类比例与最短解步数抽到各 125，其他五类全保留 |

每题每档独立生成一次完整计划，不提供地图、工具或中间反馈。思考与可见答案共用输出上限。原环境按最多 32 个实际动作回放，要求合法、到达准确目标并正确报停。超预算截断计入分母，仅服务错误重试。报告实际用量、截断率和完成率。比较 Pro 与 Flash 时只取共同 ID 和共同档位。旧 16k、64k 使用各自题单和合同。

[题面、抽题与裁判](../../experiments/task_text_baselines/src/table2b.py) · [预算与答卷账本](../../experiments/task_text_baselines/src/table2b_run.py) · [历史完整计划结果](../../experiments/task_text_baselines/results/report.md)
