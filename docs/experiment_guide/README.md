# 认知地图与 LLM 实验设定检查手册

这份手册按压缩包《认知地图LLM_叙事与主实验规划》第四节编排。先查下表找到论文表号，再到对应页看**怎么造题、谁接收什么信息、哪些参数更新、怎样选点和判分、数字从哪里来**。正文用「已有结果」标明有答卷或报告的条件，用「待补」标明规划所需的新条件。实验设计按 12 月 5 日人工决定核对；本文按论文表号索引证据。运行进度查[项目状态](../PROJECT_STATUS_AND_TODO.md)。

本机解包目录为 `tmp/audit_rar_20261203/cognitive_map_llm/`，含规划正文与原附图 `images/distance_calibration.jpg`。

## 一页看全实验

| 原规划 | 要检查的比较 | 已有证据和缺口 |
|---|---|---|
| [主实验 1 · 六任务训练、两任务留出](01-crossatt.md) | 直连 CrossAtt 1.5B 真图、假图，对比纯文本全参与未训底座 | 旧图真图已暂停，假图及 3B 纯文本已有独立终测。[逐组成绩](../../experiments/map_encoder_sft/results/six_task_sft.md) |
| [主实验 2 · 表 2a](02-transfer.md#open) | 四任务供纯文本训练和合成分布参考，另四项对两路都盲测。附件列出两代底座共 14 个拟议条件 | 旧 Qwen2.5 Exercise 2 完成 1,340/1,375。严格四任务参考集、合成选点、两代底座新表待补 |
| [主实验 2 · 表 2b](02-transfer.md#budget) | 同题比较两种前沿模型在五档推理预算下的成绩和实际 token | 有固定题上的完整计划与 16k／64k 等历史结果。五档 5k 至 80k 的同题全表待补 |
| [分析 1.1 · 地图几何与贪心](03-maps-and-tools.md#geometry) | 逐任务对照 Qmap 距离与环境精确距离，并让地图独立走到目标 | 已有分任务验收及 1,375 题贪心回放。严格 4+4 同批相关性、散点与降维图待补 |
| [分析 1.2 · CML／GCML／Qmap](03-maps-and-tools.md#cml) | 同图、同目标比较线性一步预测、20 次采样与非线性距离学习 | 有随机寻路图上的 CML 实现和结果。五种代表任务同口径横表待补 |
| [分析 1.3a · 地图怎样交给 LLM](03-maps-and-tools.md#tool) | 直接贪心、原坐标文本、Top-1、距离列表、双向量 | 原坐标小样本、排序文本 LoRA、弱图未训距离文本均有结果。只给 Top-1 与给全距离的同训练预算对照待补 |
| [分析 1.3b · 软概率与采样](03-maps-and-tools.md#sampling) | 概率校准、弱图 Pass@1/5/10、候选数 5/20/50 | 四任务 487 个起点有距离曲线与 Pass@8。指定 k、KL／秩相关与候选数缩放全表待补 |
| [分析 2.1 · 阶段一](04-three-stages.md#encoder) | 解码 A/B、跨任务 UMAP／CKA 和线性探针 | 有旧五任务读出、编号修复和局部探针。八任务加合成图的对齐矩阵与新划分读出待补 |
| [分析 2.2 · 阶段二](04-three-stages.md#qa) | 冻结底座回答到达、首项、排序、未见问法和开放问题 | 已有固定问法及排序评测。0.9786 对应 NDCG@1。未见问法、非首项与开放解释需单列验收 |
| [分析 2.3a/b/c · 阶段三](04-three-stages.md#execution) | 真实训练任务数、已见任务换条件、固定接口换图 | 历史标度、五种小 OOD 与棋子交换换图已有结果。4+4 新列待补，第二项换图为可选 |
| [分析 3.1 与 3.2](05-ablations-and-cost.md) | 只读 A／只读 B／同时读 A+B；分模块统计训练开销 | 有关闭 B、只训 A 及部分参数计数。三组完整消融与统一成本账本待补 |

## 先确认这三处设定

1. **主实验一的两个留出任务已落实**，分别是移车和 21／24 点。仓库另有同名「主实验 1」八任务联合 SFT。查六任务时用矩阵组 `crossatt_six_task`，正式条件名含 `crossatt_direct`。[六任务实际配置](../../experiments/map_encoder_sft/configs/relation_parallel_20261112/matrix.json)
2. **主实验二的划分待确认。** 大纲列有六训两留出的纯文本对照，附件提出严格 4+4。若采用后者，附件要求四个盲测任务包含上面两项，另两项只写了占位符。先把八个任务逐一绑定到参考或盲测，再确定哪些数据允许参与生成器、选点和提示调试。历史密集练习还会读取真实积木局部坐标来合成图，检查时应追到 `FramePool`。[主实验二的数据来源](02-transfer.md#blind)
3. **每个数字都要带上分母和裁判。** 1,375 题中前五项各 125 题，后三项各 250 题，合计比例与八任务等权平均会不同。地图贪心和文字排序工具由环境判到达，双向量原生格式要求模型在目标处报停。比较双方到达率时用答卷中的到达字段，单列自主完成。贪心逐题对照（本地 `runs/main1_1130/audit_1203/mechanism/exercise_final_greedy.json`） · [三阶段逐任务表](../../experiments/map_encoder_sft/results/three_stage_report.md)

## 代码与证据放在哪里

| 从什么问题开始 | 第一处入口 | 顺着看什么 |
|---|---|---|
| 动作是否合法，目标和成本怎么判？ | [任务、原文提示、地图采用、逐项结果](../../tasks/README.md) | 点相应任务的规则和 selection，再看 [StateTask](../../grounded_llm/tasks/state_graph_sft.py) 的 `transitions`、`step`、`distance` |
| 模型当时看到什么？ | [地图槽位与历史回合](../../grounded_llm/core/reader/memory.py) → [编号重排](../../grounded_llm/core/reader/numbering.py) | [模型装配](../../grounded_llm/core/reader/build.py) 选直连或双向量；[题面、示范与解析](../../grounded_llm/tasks/execution_format.py) 决定模型读到和生成的文字 |
| 哪些模块训练，实际用了哪张图？ | [条件矩阵](../../experiments/map_encoder_sft/configs/relation_parallel_20261112/matrix.json) → [模型装配与参数冻结](../../grounded_llm/core/sft/modeling.py) | 对照运行的 `config.json` 或 checkpoint 的 `state.json`，以及当批 `registry.json` 中的地图和距离。历史答卷沿用历史权重 |
| 怎样从一个失败样本追到原因？ | 六任务训练与评测样例（本地 `runs/main1_1130/audit_1203/训练与评测样本.md`） → [逐题执行](../../experiments/map_encoder_sft/src/execution_sft.py) 的 `rollout` | 按题号取 `cases.jsonl`，逐回合看当前状态、候选数、原始回答、解析动作、到达和停止；再对照同一节点的 `metrics.json` |
| 原始记录在哪台机？ | [机器与存储手册](../../DEVELOPMENT_MACHINES.md) | 本机 `D:\Grounded_llm`；022 共享根 `/storage/zhangyueLab/wengyixuan/fzz`；028 根 `/ssdwork/zhanghanyue/grounded_llm`。正文给出各批次子目录。`runs/` 和 `tmp/` 为 Git 外的本地证据路径，克隆仓库后可按机器与批次找原件 |

在本机项目根用 PowerShell 展开某一条件即可检查合并后的参数。把条件名替换成各分册给出的名字可查其他组。

```powershell
Set-Location D:\Grounded_llm
$m = 'experiments/map_encoder_sft/configs/relation_parallel_20261112/matrix.json'
.\.venv\Scripts\python.exe -m grounded_llm.core.config list $m
.\.venv\Scripts\python.exe -m grounded_llm.core.config show "${m}#crossatt_direct_real_15b"
```

### 用两个只读检查确认找对了实验

```powershell
$trace = Get-Content -Raw -Encoding utf8 'runs/main1_1130/audit_1203/part3_exercise_final.json' | ConvertFrom-Json
$trace.all | Select-Object n, arrived, first_action_hits, action_turns
rg -n 'def pseudo_timeline|class TwoVectorHeads|class MapTokenReader|def rollout' grounded_llm/core/reader experiments/map_encoder_sft/src/execution_sft.py
```

第一条结果应为 1,375 题、到达 1,306 题、首步命中 1,375 次、实际动作 13,078 次，对应**已训练的文字排序工具**。第二条把伪图替换、阶段一读出、双向量写入和最终执行定位到源码行。

## 研究资料从哪里读

- **实验范围**以微信附件 `cognitive_map_llm(1).rar` 内《认知地图LLM_叙事与主实验规划》第四节为序。第二节的纯合成选点、宽先验对照和 A/B 消融分别并入主实验二、分析三。飞书《论文大纲》记录研究问题及纯文本对照的 6+2 方案。[论文大纲](https://zcnhpsd26tyi.feishu.cn/wiki/PAdVwQ2IviyP2iki6eicHGg7nC7)
- **实验演变**可按“早期 Flan 多任务 → 五任务三阶段 → 合成练习迁移”阅读。报告中的逐任务最佳节点、开发选点的单一 checkpoint 和独立终测各有不同用途。[Flan 4／5／6 类结果](https://zcnhpsd26tyi.feishu.cn/wiki/ZNcLwMfkPi3qCVkpGiJc8Eztnoe) · [11 月 24 日周会](https://zcnhpsd26tyi.feishu.cn/wiki/F6bJwmtfHivSsckQ17vc8vHFnee) · [Exercise 汇报](https://zcnhpsd26tyi.feishu.cn/wiki/Nzk5wPbvniGqZJkjtN0cK1VjnRe)
- **机制与基线**可分别查接口示例、四任务概率图和纯文本完整计划。[双向量地图架构](https://zcnhpsd26tyi.feishu.cn/wiki/HrmvwDviQio2uXk9LGicRG3on4l) · [不确定性与采样](https://zcnhpsd26tyi.feishu.cn/wiki/TImqw9CekiLXvxkIGNHcwGkfnub) · [五任务文字强基线](https://zcnhpsd26tyi.feishu.cn/wiki/WPHhwj8IGiWkbJkKxQGcG6zKnWd)
