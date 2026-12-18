# 论文实验与证据索引

按论文原表号查协议，按 12 月 17 日[交接记录](../EXPERIMENT_HANDOFF_20261217.md)的 01–06 查结果与原件。**待补**表示现有证据还无法回答该问题。采用条件与资源安排见[项目状态](../PROJECT_STATUS_AND_TODO.md)。

| 交接 | 论文位置与协议 | 结果与解读 |
|---|---|---|
| 01 | [主实验一 · 六任务全参](01-crossatt.md) | [六任务结果](../../experiments/map_encoder_sft/results/six_task_sft.md)按教师、排序监督和样本量分批。60,000 条同排序组可比较坐标作用，旧教师文本只供跨批参照 |
| 02 | [主实验二 · 表 2a 开源模型](02-transfer.md#open) | [四任务文本](../../experiments/map_encoder_sft/results/three_stage_evidence.md#12-月-9-日终测核对)与[地图接口](../../experiments/map_encoder_sft/results/three_stage_report.md)使用不同训练信息和开发集。最终用同一批真实题 |
| 03 | [表 2b · 推理预算](02-transfer.md#budget) | [完整计划对照](../../experiments/task_text_baselines/results/table2b_deepseek_pro_flash.md)分原题集与同题子集。模型一次作答，环境回放全程 |
| 04 | [分析 1.1 地图与贪心](03-maps-and-tools.md#geometry) · [1.2 CML／GCML](03-maps-and-tools.md#cml) · [1.3 文字工具](03-maps-and-tools.md#tool)与[采样](03-maps-and-tools.md#sampling) | [V3 贪心与换图](../../experiments/map_encoder_sft/results/exercise_random.md#固定-v3-八任务终测)已有同题记录。旧图 Pass@8、完整排序工具另列。统一几何相关性、同预算建图和文字对照待补 |
| 05 | [分析 2.1 编码](04-three-stages.md#encoder) · [2.2 语言读出](04-three-stages.md#qa) · [2.3 执行](04-three-stages.md#execution) | [分阶段证据](../../experiments/map_encoder_sft/results/three_stage_evidence.md)区分合成验收、历史同题复评和整题执行。严格四留出的真实终测、开放问答待补 |
| 06 | [分析 3.1 消融与 3.2 开销](05-ablations-and-cost.md) | [配对首步](../../experiments/map_encoder_sft/results/six_task_sft.md#cube-probe)与历史 A/B 干预可查。严格 4+4 下的单通道重训和统一开销账待补 |

## 读表前核对三件事

1. **训练范围。** 主实验一为 6+2，主实验二为 4+4。八数码和棋子交换只在前者参与训练。另有[八任务联合 SFT](../../experiments/map_encoder_sft/archive/joint_sft.md)，即使旧名也叫主实验一，仍按八任务归档。
2. **信息来源。** 新任务可有自己的 Qmap。四参考 Exercise2 的合成练习使用参考任务几何和积木局部帧，随机图独立生成，旧 Exercise 的真实开发选点只适用于旧组。[数据边界](02-transfer.md#blind)
3. **分母与停止。** 主实验一有 2,500 题。主实验二五类各 125 题、三类各 250 题，共 1,375 题，宏平均按任务等权。表 2b 的配对子集每类 125 题。贪心和文字排序工具由环境在到达时停止，连续执行模型还须自主报停。

## 代码与证据放在哪里

| 从什么问题开始 | 第一处入口 | 顺着看什么 |
|---|---|---|
| 动作是否合法，目标和成本怎么判？ | [任务、原文提示、地图采用、逐项结果](../../tasks/README.md) | 点相应任务的规则和 selection，再看 [StateTask](../../grounded_llm/tasks/state_graph_sft.py) 的 `transitions`、`step`、`distance` |
| 模型当时看到什么？ | [地图槽位与历史回合](../../grounded_llm/core/reader/memory.py) → [编号重排](../../grounded_llm/core/reader/numbering.py) | [模型装配](../../grounded_llm/core/reader/build.py) 选直连或双向量；[题面、示范与解析](../../grounded_llm/tasks/execution_format.py) 决定模型读到和生成的文字 |
| 哪些模块训练，实际用了哪张图？ | [条件矩阵](../../experiments/map_encoder_sft/configs/relation_parallel_20261112/matrix.json) → [模型装配与参数冻结](../../grounded_llm/core/sft/modeling.py) | 对照运行的 `config.json` 或 checkpoint 的 `state.json`，以及当批 `registry.json` 中的地图和距离。历史答卷沿用历史权重 |
| 怎样从一个失败样本追到原因？ | 六任务训练与评测样例（本地 `runs/main1_1130/audit_1203/训练与评测样本.md`） → [逐题执行](../../experiments/map_encoder_sft/src/execution_sft.py) 的 `rollout` | 按题号取 `cases.jsonl`，逐回合看当前状态、候选数、原始回答、解析动作、到达和停止；再对照同一节点的 `metrics.json` |
| 原始记录在哪台机？ | [机器与存储手册](../../DEVELOPMENT_MACHINES.md) | 本机 `D:\Grounded_llm`；018、022 共享根 `/storage/zhangyueLab/wengyixuan/fzz`；028 有 SSD 与 home 两处运行根，按[各批路径表](../EXPERIMENT_HANDOFF_20261217.md#paths)定位。正文给出各批次子目录。`runs/` 和 `tmp/` 为 Git 外的本地证据路径，克隆仓库后可按机器与批次找原件 |

在本机项目根用 PowerShell 展开某一条件即可检查合并后的参数。把条件名替换成各分册给出的名字可查其他组。

```powershell
Set-Location D:\Grounded_llm
$m = 'experiments/map_encoder_sft/configs/relation_parallel_20261112/matrix.json'
.\.venv\Scripts\python.exe -m grounded_llm.core.config list $m
.\.venv\Scripts\python.exe -m grounded_llm.core.config show "${m}#crossatt_direct_real_ranked_15b"
```

### 用两个只读检查确认找对了实验

```powershell
$trace = Get-Content -Raw -Encoding utf8 'runs/main1_1130/audit_1203/part3_exercise_final.json' | ConvertFrom-Json
$trace.all | Select-Object n, arrived, first_action_hits, action_turns
rg -n 'def pseudo_timeline|class TwoVectorHeads|class MapTokenReader|def rollout' grounded_llm/core/reader experiments/map_encoder_sft/src/execution_sft.py
```

第一条结果应为 1,375 题、到达 1,306 题、首步命中 1,375 次、实际动作 13,078 次，对应**已训练的文字排序工具**。第二条把伪图替换、阶段一读出、双向量写入和最终执行定位到源码行。

## 研究资料从哪里读

- **原规划**按微信附件 `cognitive_map_llm(1).rar` 内《认知地图LLM_叙事与主实验规划》第四节编排。本机解包目录为 `tmp/audit_rar_20261203/cognitive_map_llm/`。第二节的纯合成选点、宽先验对照和 A/B 消融分别并入主实验二、分析三。早期大纲与详细规划的划分差异已由 12 月 6 日决定解决。[论文大纲](https://zcnhpsd26tyi.feishu.cn/wiki/PAdVwQ2IviyP2iki6eicHGg7nC7)
- **实验演变**可按“早期 Flan 多任务 → 五任务三阶段 → 合成练习迁移”阅读。报告中的逐任务最佳节点、开发选点的单一 checkpoint 和独立终测各有不同用途。[Flan 4／5／6 类结果](https://zcnhpsd26tyi.feishu.cn/wiki/ZNcLwMfkPi3qCVkpGiJc8Eztnoe) · [11 月 24 日周会](https://zcnhpsd26tyi.feishu.cn/wiki/F6bJwmtfHivSsckQ17vc8vHFnee) · [Exercise 汇报](https://zcnhpsd26tyi.feishu.cn/wiki/Nzk5wPbvniGqZJkjtN0cK1VjnRe)
- **机制与基线**可分别查接口示例、四任务概率图和纯文本完整计划。[双向量地图架构](https://zcnhpsd26tyi.feishu.cn/wiki/HrmvwDviQio2uXk9LGicRG3on4l) · [不确定性与采样](https://zcnhpsd26tyi.feishu.cn/wiki/TImqw9CekiLXvxkIGNHcwGkfnub) · [五任务文字强基线](https://zcnhpsd26tyi.feishu.cn/wiki/WPHhwj8IGiWkbJkKxQGcG6zKnWd)
