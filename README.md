# Grounded LLM with Cognitive Maps

研究显式状态地图能否帮助 LLM 判断状态关系、选择动作，并迁移到新目标和任务。环境提供真实状态与合法后继，各任务独立训练 Qmap，同一个 LLM 通过 cross-attention 读取地图。

## 项目主线

```text
任务规则与状态 → Qmap 状态向量 → Encoder 关系特征 → LLM 文字回答与动作 → 环境执行
                 地图关系质量     关系保留与泛化      读取、行动与停止
```

这三层分别验证。当前进展、缺口和工作顺序只维护在[项目状态](docs/PROJECT_STATUS_AND_TODO.md)，研究主张与比较条件见[研究简述](docs/RESEARCH_BRIEF.md)。

## 阅读入口

| 要做什么 | 入口 |
|---|---|
| 跟进当前 Encoder 与 LLM 实验 | [实验入口](experiments/map_encoder_sft/README.md)、[设计](experiments/map_encoder_sft/THREE_STAGE_DESIGN.md)、[结果](experiments/map_encoder_sft/results/three_stage_report.md) |
| 查看任务、地图与采用范围 | [任务索引](tasks/README.md)、[Qmap 结果](tasks/QMAP_INVENTORY.md) |
| 查找实验条件、实现与结果 | [条件矩阵与复用索引](experiments/README.md#查找条件实现与结果)、[Qmap 方法](tasks/QMAP_METHOD.md) |
| 查看提示原文 | 各任务 `prompts/README.md`；[TASK_TEXTS.md](TASK_TEXTS.md) 是生成副本 |
| 连接机器或定位产物 | [开发机手册](DEVELOPMENT_MACHINES.md) |
| 了解协作约定 | [AGENTS.md](AGENTS.md) |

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
