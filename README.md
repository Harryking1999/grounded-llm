# Grounded LLM with Cognitive Maps

给定当前局面、目标和合法动作，语言模型能否借助任务专用的向量表示，更快学会求解？如果读图和行动可以分开训练，换到新任务时，能否只换地图就开始工作？

在这里，**环境**列出动作及真实后继，执行模型选择并判定目标是否达成。**Qmap** 把当前状态、目标和后继编码成向量，向量间的距离给出候选排序。**语言模型**读取题面和可用信息，选择动作，并在达到目标时主动报停。这三部分各有独立的评测。

**从[项目状态与待办](docs/PROJECT_STATUS_AND_TODO.md)开始。** 查问题与判断依据读[研究简述](docs/RESEARCH_BRIEF.md)，按论文表号查[实验协议](docs/experiment_guide/README.md)，复核断点与题号查[最近一次交接](docs/EXPERIMENT_HANDOFF_20261217.md)。

## 两个主实验

| 问题 | 怎么比较 | 读结果时先看什么 |
|---|---|---|
| [专用表示与样本效率](docs/experiment_guide/01-crossatt.md) | 六类任务训练，留出移车和 21／24 点。直连门控交叉注意力将每个地图向量送入语言模型。比较真图、固定伪坐标和纯文本全参微调 | [六任务结果](experiments/map_encoder_sft/results/six_task_sft.md)按教师和监督分批。独立终测共 2,500 题。判断坐标贡献要比较同批真假图 |
| [读图接口与跨任务迁移](docs/experiment_guide/02-transfer.md) | 四类任务供参考，四类留出。先学两个向量表达的关系，再与冻结的语言底座对齐，最后用 LoRA 学行动与停止。固定接口后换入各任务的地图 | [三阶段结果](experiments/map_encoder_sft/results/three_stage_report.md)区分合成开发、历史单步诊断和 1,375 题真实终测。新任务仍需要自己的地图 |

[地图与文字工具](docs/experiment_guide/03-maps-and-tools.md)检验环境和地图本身能解多少题。[分阶段读出](docs/experiment_guide/04-three-stages.md)与[消融和开销](docs/experiment_guide/05-ablations-and-cost.md)检验模型从向量中读到了什么、实际用了多少，以及训练与推理成本。一次提交完整计划的[文字基线](experiments/task_text_baselines/README.md)单独报告。

## 在仓库中找什么

| 需要 | 入口与职责 |
|---|---|
| 任务规则、数据与地图身份 | [任务索引](tasks/README.md) · [V3 冻结清单](experiments/map_encoder_sft/configs/stage0_release_v3.json) · [Qmap 方法](tasks/QMAP_METHOD.md) · [旧图验收](tasks/QMAP_INVENTORY.md) |
| 训练与评测 | [实验索引](experiments/README.md) · [地图与语言接口](experiments/map_encoder_sft/README.md)。各实验的 `configs/` 存条件，`src/` 存编排，`results/` 存结果及证据入口 |
| 规则实现和公共组件 | [任务适配与裁判](grounded_llm/tasks/) · [编码器、地图读取和训练](grounded_llm/core/)。依赖方向为实验 → 任务 → core，实验也可直接复用 core |
| 提示原文 | 各任务 `prompts/README.md`，由 `python -m tasks.export_texts` 生成 [TASK_TEXTS.md](TASK_TEXTS.md) |
| 协作、机器与恢复 | [协作约定](AGENTS.md) · [机器手册](DEVELOPMENT_MACHINES.md)。模型、原始答卷和运行目录保存在 Git 外 |
| 历史与延伸讨论 | [历史实验](experiments/README.md#历史实验与仍在使用的依赖) · [决策沿革](docs/archive/DECISIONS_20261204_13.md) · [棋类价值表示试点](docs/VALUE_REPRESENTATION_028.md) |
| 文献 | [相关工作](RELATED_WORK.md) · [GCML 任务来源](docs/GCML_TASKS.md) · WorMI [精读](docs/WORMI_PAPER_READING_REPORT.md)与[分享稿](docs/WORMI_READING_REPORT.md) |
