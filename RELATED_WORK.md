# 相关工作

本文考察为任务关系学习专用表示的效率，以及语言模型复用独立认知模块的条件。人类功能分工提供动机，地图模型给出关系表示和决策机制，接入外部模型的工作提供接口参照。这些证据各自回答不同层次的问题。[研究简述](docs/RESEARCH_BRIEF.md)

## 语言与非语言任务的功能分工

**Functional specificity for high-level linguistic processing in the human brain**（Evelina Fedorenko、Michael K. Behr、Nancy Kanwisher，*PNAS*，2011）。作者在个体内定位语言响应区域，再测算术、工作记忆、认知控制和音乐等任务中的反应，发现高层语言加工有功能选择性。这启发我们在工程模型中分别考察语言交互和任务求解。采用何种模块、两者如何通信，仍由模型对照检验。[论文](https://doi.org/10.1073/pnas.1112937108)

## 认知地图如何组织任务关系

**A map of abstract relational knowledge in the human hippocampal–entorhinal cortex**（Mona M. Garvert、Raymond J. Dolan、Timothy E. J. Behrens，*eLife*，2017）。参与者接触由图上随机游走生成的物体序列，后续 fMRI 反应体现了物体间的抽象关系。它为研究非空间任务的关系地图提供动机。将操作步数或成本作为逻辑距离，是本项目需要逐任务验证的建模选择。[论文](https://doi.org/10.7554/eLife.17086)

### 预测性地图与目标变化

**The hippocampus as a predictive map**

Kimberly L. Stachenfeld、Matthew M. Botvinick、Samuel J. Gershman，*Nature Neuroscience*，20:1643–1653，2017。

[论文](https://doi.org/10.1038/nn.4650) · [作者存档 PDF](https://gershmanlab.com/pubs/Stachenfeld17.pdf)

**核心主张。** 作者用后继表征（successor representation，SR）解释海马体的预测性地图：给定行为策略，每个状态对应一个向量，记录从这里出发对各状态的折扣预期访问次数。因此，两状态的表征相似性可以由其未来访问模式决定，而不只由当前位置的几何距离决定。将该向量与奖励函数结合，可在奖励位置改变、策略暂时不变时快速重算状态价值。论文还以 SR 的低维特征向量解释内嗅皮层网格细胞的部分结构，并讨论其与子目标发现的联系。

![Stachenfeld 等 Fig. 1：保持后继表征不变，按不同奖励函数重算状态价值](docs/figures/related_work/sr_predictive_map_fig1.png)

*首图 a 是状态 s⁴ 的 SR 向量；b–d 保持该向量不变，改变各状态的奖励后，s⁴ 的价值分别为 0.1、0.4 和 0.98。图源：Stachenfeld 等，Fig. 1；图内内容未改动。*

**证据与边界。** 论文主要提出计算模型，并模拟方向偏好、障碍物及非空间图社区等既有神经实验现象；这些吻合支持预测性表征的解释，SR 中的“未来”依赖所用策略、转移概率和时间折扣，作者也指出，换奖励后最优策略可能改变，旧 SR 算出的价值仍基于原策略，需要随新行为更新。

**与本项目的关系。** 可以用多步后果检查两个外观不同的积木状态是否值得采用相近表示。旧积木 Qmap 学习跨目标的最短步数与不可达关系。SR 则依赖给定策略下的折扣访问分布。两种表示对换目标和换策略的预测可以分别检验。

### 从地图生成面向目标的轨迹

**Neural sampling from cognitive maps enables goal-directed imagination and planning**

Hui Lin、Yukun Yang、Rong Zhao、Giovanni Pezzulo、Wolfgang Maass，*Nature Machine Intelligence*，2026。

[论文](https://doi.org/10.1038/s42256-026-01254-4) · [代码](https://github.com/LH-cbicr/GCML)

**摘要。** 将状态与动作放进同一个认知地图空间，通过局部学习预测动作后的状态，再利用目标方向和随机采样生成候选轨迹。论文在空间导航、抽象图寻路和积木分解中展示了这种规划方式；规划器本身不依赖 LLM。

![GCML Fig. 1：从二维认知地图采样面向目标的轨迹](docs/figures/related_work/gcml_fig1.png)

*首图展示二维地图、动作读出和不同噪声下的想象轨迹。图源：Lin 等，Fig. 1；从原 PDF 提取，图内内容未改动，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。*

**与本项目的关系。** GCML 的 Q/V 转移学习启发了早期寻路与积木实验。当前研究进一步区分地图自身能否组织关系、程序能否沿地图贪心到达，以及语言模型能否利用地图。比较采样与贪心时，需要注明监督、真实后继和尝试预算。[项目中的 GCML 任务来源](docs/GCML_TASKS.md)

## 状态表示、语言读取与规划

### 汉诺塔中的状态保持与使用

**Transformers Struggle to Use Their Emergent World Models: Revisiting the Tower of Hanoi, and the Illusion of Thinking**

Devin Pereira、Willem Zuidema，arXiv 预印本，2026。

[摘要](https://arxiv.org/abs/2608.07077) · [PDF](https://arxiv.org/pdf/2608.07077)

**摘要。** 作者用汉诺塔检查 Transformer 的内部状态表示。小模型及两种 Qwen 系大推理模型在题目末尾已有可解码的状态空间结构，长生成过程中表征会退化，状态解码与规划完成分别评估。在四盘实验中，借助外部符号状态跟踪并持续注入对应状态表征，Qwen3.6-27B 的最优解数从 33/81 提升到 59/81；DeepSeek 蒸馏模型的恢复较弱。

![汉诺塔论文 Fig. 1：tower-to-tower 与 flat-to-flat](docs/figures/related_work/hanoi_state_fig1.png)

*首图区分整塔搬运与起终点均分散的任务；它是任务示意，状态退化与注入结果见正文第 5 节。图源：Pereira、Zuidema，Fig. 1；从原 PDF 提取，图内内容未改动，[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)。*

**与本项目的关系。** 可解码的状态在长生成中退化，使“有表示”“能持续读取”和“能据此行动”成为三个可分辨的问题。本项目每步由环境刷新状态，因而需要独立评估关系读出和连续执行。自主状态维护还需要另设条件。

### 用语言模型预测后继并搜索

**Reasoning with Language Model is Planning with World Model**

Shibo Hao 等，*EMNLP*，2023。

[论文](https://aclanthology.org/2023.emnlp-main.507/) · [arXiv PDF](https://arxiv.org/pdf/2305.14992)

**摘要。** RAP 将推理显式视为规划，并维护推理过程中的 world state。同一个 LLM 既充当 reasoning agent，也被复用为 world model：后者根据当前 state 和 action 预测后续 state。RAP 再结合 reward 与蒙特卡洛树搜索（MCTS），探索并比较多个推理或动作路径。其重要动机是 LLM 缺乏可靠的内部 world model，难以预测状态和模拟动作的长期后果。

![RAP Fig. 1：LLM world model 与规划搜索](docs/figures/related_work/rap_fig1.png)

*首图对比直接生成推理链与基于 world state、reward 和搜索的 RAP。图源：Hao 等，Fig. 1；从 [EMNLP 正式论文 PDF](https://aclanthology.org/2023.emnlp-main.507.pdf) 提取，图内内容未改动，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。*

**与本项目的关系。** RAP 用 LLM 模拟动作后果，并让搜索比较路径。本项目由环境提供真实后继，地图提供关系表示，语言模型读出并选择动作。比较两者时应逐项注明转移来源、搜索预算和反馈次数。

## 模块化学习与通用接口

### WorMI 的领域模型检索与融合

**World Model Implanting for Test-time Adaptation of Embodied Agents**

Minjong Yoo、Jinwoo Jang、Sihyung Yoon、Honguk Woo，*ICML*，2025。

[论文](https://proceedings.mlr.press/v267/yoo25a.html) · [代码](https://github.com/mjyoo2/WorMI) · [带原图的精读分享报告](docs/WORMI_READING_REPORT.md)

WorMI 将已见领域轨迹训练出的 Llama-1B 模型检索并接入冻结 Llama-3B。公开实现先在同一 token 位置融合多个 WM，再通过跨 token attention 注入主模型，在 benchmark 内留出任务／场景上取得收益。该架构为直连 CrossAtt 提供接口设计参考。WorMI 检索的是隐式领域知识，本文考察的是显式状态关系能否跨任务复用。WorMI 的留出结果尚未分离状态估计、转移预测和规划的各自贡献。精读报告给出数据来源、两级数据流和层配置。

本项目将接口复用落实为可检验的问题。各任务分别建图，固定共享 Encoder、投影、语言底座与格式 LoRA，接入新图后，模型还能判断目标、选择合法动作并正确停止吗？固定接口换图、直接地图贪心和匹配输入信息的文字工具，是区分地图质量、接口复用和语言贡献的三个对照。[三阶段与换图结果](experiments/map_encoder_sft/results/three_stage_report.md)
