# 隐状态监督与两阶段训练

**思路：先让模型读出地图关系，再学习利用这些信息回答和行动。**

状态：框架已定，尚未实现或排队。现有架构见[地图编码设计](DESIGN.md)，当前成绩见[结果报告](results/report.md)。

## 要解决的问题

- 现有地图模块同时承担两件事：传递地图信息、帮助模型生成规定格式的答案。
- 本试点检验：把这两件事分开训练，能否改善寻路表现，以及对新目标、新任务的适应。

## 第一阶段：让模型读出地图关系

### 输入与监督位置

- 保留任务文字、之前的推理／交互历史和本轮环境信息。
- 每轮更新后，取**第 1 个推理 token 的最后一层内部表示（hidden），暂定 n=1**。
- 沿用原有地图注入时间线；n=1 只规定监督位置。

### 监督什么

在这个位置接三个简单的线性预测头（head）：

1. **是否到达：**当前状态是否满足完整目标。
2. **选哪个候选：**预测当前动作菜单中的候选编号，保留并列最优。
3. **候选如何排序：**预测当前状态与候选到目标的远近顺序，保留并列。

标签沿用已有数据：到达由环境精确判断；编号与排序由地图标签提供。过桥选动作仍计入实际耗时。

### 怎么训练

- 固定 Qmap 和原 LLM 参数，训练地图编码器（encoder）、读取模块（cross-attention）及三个预测头。
- 用已有轨迹提供语言上下文（teacher forcing），以三个预测任务训练地图模块；这一阶段不用原答案的文本生成损失，也不启用 LoRA。
- 保留穿过冻结主干的反向传播，让监督信号能更新地图模块。

图中绿色为训练、灰色为冻结、紫色为监督位置；读取块在原接入层重复。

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

## 第二阶段：学习利用信息回答和行动

第一阶段通过留出数据检验后：

1. 固定训练好的地图编码器及全部读取参数。
2. 只训练 LLM 上新增的适配参数（LoRA），沿用原任务文字和轨迹答案。
3. 学习输出排序、理由、动作和停止；执行时由模型自己生成，三个预测头不参与决策。

这一阶段也学习如何调用地图信息，不能简单理解为只学输出格式。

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

## 两阶段的训练范围

| 模块 | 第一阶段 | 第二阶段 |
|---|---|---|
| Qmap、LLM 原参数（含输出头） | 固定 | 固定 |
| 地图编码器、输入投影、角色／编号表示 | 训练 | 固定 |
| 地图读取模块、输出投影、门控 | 训练 | 固定 |
| 三个预测头 | 训练 | 仅供诊断 |
| LoRA | 不启用 | 训练 |

## 已定事项与待定事项

### 已定

- 沿用现有多任务数据、已采用地图及训练／留出划分。
- 保留语言输入，分两个阶段训练；首轮固定 n=1。后续 token 只作为首位置效果不足时的备选。
- 若第一阶段加入某类留出任务，该类就已接触训练，须单列，不能继续算作完整未见的新任务。

### 实现前确认

1. token1 的索引与输入方式，避免答案开头提前透露是否到达。
2. 编码器的共同／配对方式、K/V 来源，以及 LoRA 的插入位置。
3. 可变候选与并列标签的处理、损失权重和预算；正式数值维护在配置中。

## 怎样判断有效

- **第一阶段：**在未参与训练的数据上检验三个预测任务；保持文字不变、改变地图内容，检查预测是否随地图变化。
- **第二阶段：**检验自主输出的排序、动作、到达和正确停止；重点看寻路及新目标，并继续检查是否使用地图。

内部信息能被读出，是第一阶段的目标；能否用它完成任务，要看第二阶段的实际执行。
