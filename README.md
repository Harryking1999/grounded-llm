# Grounded LLM with Cognitive Maps

面对有明确状态、动作和目标的任务，什么表示最适合学习其关系？任务认知能否单独学习，再由同一个语言模型读取并与人交互？本项目用认知地图检验这两个问题。每个任务的 Qmap 将状态映射为向量，让当前状态、目标和合法后继的远近可以比较。环境逐步提供状态与后继，并执行模型选择的动作。

## 研究主线

| 论文中的位置 | 比较与观察 |
|---|---|
| 动机实验（主实验一）· 专用表示的效率 | 在匹配教师和预算的条件下，比较 1.5B 真实地图、假地图和 1.5B／3B／7B 无图纯文本全参 SFT。地图组用无额外 Encoder 的直连 Gated CrossAtt。看收敛曲线和独立完成率。 |
| 迁移主实验（主实验二）· 任务认知与语言交互分开学习 | 共享 Encoder 将地图关系读成两个向量，投影对齐到冻结的 LLM，最后以 LoRA 学习行动与停止。用 Exercise 合成练习训练接口，固定各模块后替换任务 Qmap，检验能迁移哪些能力。 |
| 分析实验 · 收益来自哪里 | 对照地图几何、地图贪心和文本工具，分别检查三个阶段、固定模型换图的效果，以及建图、训练和推理的实际成本。 |

[研究简述与比较依据](docs/RESEARCH_BRIEF.md) · [当前决策、结果与待确认项](docs/PROJECT_STATUS_AND_TODO.md) · [论文实验与证据入口](docs/experiment_guide/README.md)

## 阅读入口

| 要做什么 | 入口 |
|---|---|
| 查看主实验一的成绩与条件 | [六任务开发曲线与独立终测](experiments/map_encoder_sft/results/six_task_sft.md)、[直连 CrossAtt 协议](docs/experiment_guide/01-crossatt.md)、[八任务旧组归档](experiments/map_encoder_sft/archive/joint_sft.md) |
| 查看双向量与 Exercise 的历史结果 | [实验入口](experiments/map_encoder_sft/README.md)、[三阶段设计](experiments/map_encoder_sft/THREE_STAGE_DESIGN.md)、[分任务结果](experiments/map_encoder_sft/results/three_stage_report.md) |
| 查看任务、地图与采用范围 | [任务索引](tasks/README.md)、[Qmap 验收](tasks/QMAP_INVENTORY.md)、[建图方法](tasks/QMAP_METHOD.md) |
| 查找实验实现与复用入口 | [实验索引](experiments/README.md) |
| 查看提示原文 | 各任务 `prompts/README.md`，汇总副本见 [TASK_TEXTS.md](TASK_TEXTS.md) |
| 查看协作与远端工作方法 | [协作约定](AGENTS.md)、[机器手册](DEVELOPMENT_MACHINES.md) |

## 目录职责

| 位置 | 内容 |
|---|---|
| `tasks/` | 任务阅读入口、提示、数据说明与地图采用记录 |
| `grounded_llm/core/` | 共用 Q 编码器、距离、采样、地图读取与 SFT |
| `grounded_llm/tasks/` | 任务规则、状态编码、标签、数据适配与裁判 |
| `experiments/` | 配置、实验编排与结果；已退出主线的设计和报告放对应 `archive/` |
| `docs/` | 研究定义、唯一状态页与文献报告；旧会议和批注放 `archive/` |
| `runs/`、`logs/`、`outputs/`、`tmp/` | Git 外的运行产物和临时工作；按具体任务读取 |
| `data/`、`literature_review/` | 数据与文献工作材料 |

## 代码依赖与接入

依赖方向为 `experiments → grounded_llm/tasks → core`；实验也可直接调用 core。Qmap 按任务编排、复用数值组件，SFT 共用编码、组批与训练。新增条件先找[现有接口](experiments/README.md#先复用这些实现)，由配置或任务适配表达。旧导入路径仍服务缓存和历史复现。

历史比较从[实验索引](experiments/README.md#历史实验与仍在使用的依赖)进入。文献见 [RELATED_WORK](RELATED_WORK.md)、[GCML 任务来源](docs/GCML_TASKS.md)、WorMI [精读](docs/WORMI_PAPER_READING_REPORT.md)与[分享稿](docs/WORMI_READING_REPORT.md)。
