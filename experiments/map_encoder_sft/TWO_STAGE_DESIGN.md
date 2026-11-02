# 隐状态监督与两阶段训练

本方案为现有地图编码比较之后的后续试点，先确定框架与关键位置。现有架构见[地图编码设计](DESIGN.md)，数据与实现入口见[README](README.md)。

## 问题与基本思路

现有冻结 LLM 组通过答案的 next-token loss，同时训练地图 encoder 和 cross-attention 读取模块。这套参数既要传递地图关系，也要帮助冻结主干生成排序、理由、动作与停止的文字格式。两类学习是否相互牵制、是否影响寻路和迁移，是本试点要检验的假设；现有结果见[读取机制诊断](results/report.md#读取机制训练loss表征与地图干预)。

基本思路是：**先让 encoder 对齐 LLM 内部的特征，监督 LLM 的 hidden 能输出地图排序、候选编号和是否到达；等这些关系能够读出后，再冻结地图读取通路，训练 LLM 看着 encoder 信息说话的 LoRA。** 原 LLM 主干和 Qmap 始终冻结。这里的“对齐”先以关系能够从 LLM hidden 中读出为操作目标，是否能被语言生成和决策实际使用，由第二阶段检验。

## 架构图

两图中的 cross-attention 与 decoder 读取块在原接入层逐层重复，保留本轮地图的时间线隔离。绿色为训练模块，灰色为冻结模块，紫色标出第一阶段的 hidden 监督位置；虚线表示监督输入或 LoRA 增量。

### 第一阶段：关系信息进入 hidden

```mermaid
flowchart TB
    statesOne["当前、目标、全部合法后继"] --> qmapOne["Qmap：冻结"]
    qmapOne --> encoderOne["地图投影、角色与编号、encoder：训练"]
    textOne["任务语言、历史、当前环境信息"] --> inputOne["本层 LLM 输入 hidden"]
    encoderOne -->|"编码后的地图特征"| readOne["Cross-attention、输出投影与门控：训练"]
    inputOne -->|"Q 与残差"| readOne
    readOne --> decoderOne["原 LLM decoder：冻结；读取块逐层重复"]
    decoderOne -->|"取最后一层"| hiddenOne["每轮第 1 个推理 token 的 hidden：n=1"]
    hiddenOne --> goalHead["是否到达 head：训练"]
    hiddenOne --> actionHead["候选编号 head：训练"]
    hiddenOne --> rankingHead["排序顺序 head：训练"]
    goalHead --> lossOne["结构化监督损失"]
    actionHead --> lossOne
    rankingHead --> lossOne
    labelsOne["已有目标判断、动作与排序标签"] -.->|"仅进入损失"| lossOne
    classDef trainable fill:#e6f4ea,stroke:#398456,color:#143d25;
    classDef frozen fill:#edf0f4,stroke:#7a8797,color:#243247;
    classDef focus fill:#eee7fa,stroke:#8b62bb,color:#4b2e6d;
    class encoderOne,readOne,goalHead,actionHead,rankingHead trainable;
    class qmapOne,decoderOne frozen;
    class hiddenOne focus;
```

第一阶段不启用 LoRA，也不计算原答案的文本生成损失。结构化损失的梯度穿过冻结主干，更新 head、cross-attention 和地图 encoder；冻结主干参数不等于切断反向传播。

### 第二阶段：调用信息并生成答案

```mermaid
flowchart TB
    statesTwo["当前、目标、全部合法后继"] --> qmapTwo["Qmap：冻结"]
    qmapTwo --> encoderTwo["第一阶段地图投影、角色与编号、encoder：冻结"]
    textTwo["任务语言、历史、当前环境信息"] --> inputTwo["本层 LLM 输入 hidden"]
    encoderTwo -->|"沿用第一阶段地图读取"| readTwo["第一阶段 cross-attention、输出投影与门控：冻结"]
    inputTwo -->|"Q 与残差"| readTwo
    readTwo --> decoderTwo["原 LLM decoder：冻结；读取块逐层重复"]
    loraTwo["LLM 内的 LoRA：训练；插入位置待定"] -.->|"可训练增量"| decoderTwo
    decoderTwo --> outputHead["原 LLM 输出头：冻结"]
    outputHead --> answerTwo["排序、理由、动作或停止"]
    answerTwo --> lossTwo["原答案的 next-token loss；只更新 LoRA"]
    targetTwo["已有轨迹答案"] -.->|"训练监督"| lossTwo
    classDef trainable fill:#e6f4ea,stroke:#398456,color:#143d25;
    classDef frozen fill:#edf0f4,stroke:#7a8797,color:#243247;
    class loraTwo trainable;
    class qmapTwo,encoderTwo,readTwo,decoderTwo,outputHead frozen;
```

第二阶段加载第一阶段训练好的完整地图读取通路并冻结。训练时继续 teacher forcing，推理时由模型自主生成；第一阶段的辅助 head 不接入执行路径。LoRA 的梯度仍穿过冻结的读取运算，冻结模块本身不更新。

## 第一阶段：监督地图注入后的 LLM hidden

保留 `prompt + 之前的推理／交互历史 + 当前环境信息`，用 teacher forcing 提供已有轨迹的语言上下文。语言仍是这一阶段的输入，保留任务规则、当前状态、目标和动作菜单；不采用删掉任务描述、只留下 `reach the goal / candidate 1, 2, 3` 的方案。沿用现有认证轨迹、地图和候选对应关系，改变监督方式。

在每轮外界信息更新后，取**第 1 个推理 token 的 LLM 最后一层 hidden，暂定 n=1**。这是语言模型中的取点，不是 encoder 输出或整段回答末尾；每轮都取，不只取整条轨迹的第一个位置。现有 cross-attention 让本轮文字 token 读取本轮地图，继续沿用该时间线；n 指监督位置，不把地图注入改成只发生在 token1。

在这个 hidden 后接简单线性 head，分别监督：

- **是否到达：**当前状态是否满足完整目标，标签来自环境的精确目标判断。
- **候选编号：**当前菜单中应选的候选编号，沿用地图的动作选择标签，保留并列最优。
- **排序顺序：**当前状态与候选到目标的地图距离顺序，沿用已有排序及并列关系。过桥的动作选择仍计入即时成本，排序与动作选择保持各自定义。

这些标签只进入训练损失。第一阶段训练 head、地图 encoder 及完整 cross-attention 读取模块，梯度穿过冻结的 LLM 回到地图通路；语言上下文的 teacher forcing 与文本生成损失分开，**不以原答案的 next-token loss 训练地图通路**。这属于借用 probing 形式进行表征训练，区别于固定模型后仅拟合一个诊断探针。

token1 的自回归索引和实际喂入内容须在实现时核对，确保对应标签尚未进入上下文。现有终止／非终止答案开头不同，直接 teacher-force 正确首词可能泄露是否到达，需避免这个入口。首轮固定 n=1；只有该位置不足以支持关系读出时，才考虑 teacher-force 前面的 token、检查 token2／token3，后者不纳入首轮设置。

## 第二阶段：冻结地图通路，训练 LoRA 调用信息并输出

第一阶段的关系读出通过留出数据检验后，冻结地图 encoder 及其输入投影、角色／编号 embedding、各层 cross-attention、输出投影与门控。只训练原 LLM 上新增的 LoRA，继续使用任务语言、交互轨迹和原有排序／理由／动作／停止答案进行 SFT；辅助 head 不参与实际动作选择或停止。

这一阶段所说的“调格式”，也包含学习如何调用 hidden 中的信息形成排序、决策和停止判断。LoRA 的职责是这一整段输出过程，不能仅凭模块分开就认定它只学了句法、没有学任务关系。

| 模块 | 第一阶段 | 第二阶段 |
|---|---|---|
| 已采用 Qmap、原 LLM 主干与原输出头 | 冻结 | 冻结 |
| 地图 encoder、投影及角色／编号 embedding | 训练 | 冻结 |
| 各层 cross-attention、输出投影与门控 | 训练 | 冻结 |
| hidden 上的辅助 head | 训练 | 仅供诊断，不用于执行 |
| LLM 的 LoRA | 不启用 | 训练 |

## 已收敛的范围与待验证处

试点先检验“结构化监督读入关系 → 固定地图通路后学习语言输出”是否可行。保留语言输入、n=1 和分阶段冻结边界；few-shot 不作为分离两类学习的主要办法，也不按句子或 token 交替切换 encoder／LoRA 的训练。SAE、activation steering、换基座模型及统一地图距离公式均不作为本试点的前置步骤。

沿用现有多任务数据入口、Qmap 采用范围和训练／留出划分。整类留出任务若加入第一阶段训练，就已经接触该任务的关系监督，须另列信息条件，不能继续称为两阶段均未见的整类 OOD。具体 encoder 条件、head 的可变候选与并列处理、LoRA 插入位置、损失权重和预算在实现时收敛到配置，本文先确定框架。

第一阶段检查留出关系能否读出，并结合保持文字和候选地址不变的地图内容干预，区分文字途径与地图途径；head 读出成功本身不等于原语言输出已会使用信息。第二阶段检查自主生成的排序、动作、到达和正确停止，继续检验地图内容是否影响输出，特别关注寻路及目标迁移。现有少量样本的干预结果作为试点依据，不能替代后续完整验收。

本方案尚未实现或加入运行队列。当前只明确设计，不据此停止已有训练、占用评测卡或启动新实验。
