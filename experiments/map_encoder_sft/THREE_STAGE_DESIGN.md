# Encoder、Cross-Attention 与 LoRA 三阶段训练

**思路：先提取地图特征，再对齐读取过程，最后学习表达与地图调用。**

状态：设计阶段，尚未实现或排队。现有架构见[地图编码设计](DESIGN.md)，当前成绩见[结果报告](results/report.md)。

## 三阶段各解决什么

1. **Encoder：**地图关系能否从编码器输出中读出？
2. **Cross-Attention：**经过读取、投影和门控后，关系是否保留并进入 LLM？
3. **LoRA：**模型能否利用这些信息，生成答案并完成任务？

三个阶段复用相同数据与标签，分别训练、验收和冻结模块。

## 共用数据与三个预测任务

- 沿用现有多任务数据、已采用 Qmap、候选编号及训练／留出划分。
- 三类预测头分别判断：**是否到达、选哪个候选、候选如何排序**。
- 到达标签由环境精确判断；编号和排序沿用地图标签。保留并列最优，过桥选动作仍计入实际耗时。
- 三个头指三类任务。候选输出按最大槽位数设置，屏蔽无效槽位；可为每个候选输出分数并学习排序。排序／对比学习式损失与分类输出形式在实现时确定。

## 第一阶段：独立训练并检查 Encoder

### 连接与训练

- 只接 **Qmap → Encoder → 三类预测头**，不接 LLM 或 Cross-Attention。
- 预测头分别尝试**线性层和小 MLP**；在 Encoder 中间层、最后一层分别取点。
- 独立训练时固定 Qmap，只更新 Encoder 及任务头。

### 探测验收

- 固定 Encoder，另拟合线性／MLP 探针，检查留出数据上的读出能力。
- 训练头成绩与冻结后的探测成绩分开记录；线性和 MLP 结果也分别报告。
- 通过后，固定完整 Encoder，包括输入投影、角色／编号表示。**本阶段没有推理 token，n=1 不适用。**

```mermaid
flowchart TB
    statesOne["当前、目标、全部合法后继"] --> qmapOne["Qmap：固定"]
    qmapOne --> encoderOne["Encoder及输入投影、角色／编号：独立训练"]
    encoderOne --> tapsOne["分别取中间层与最后一层输出"]
    tapsOne --> headsOne["到达、候选编号、排序：线性／小MLP头"]
    headsOne --> lossOne["三类任务监督：更新Encoder与任务头"]
    encoderOne -.->|"验收时固定"| probeEncoder["冻结Encoder"]
    probeEncoder --> probesOne["另拟合线性／MLP探针：留出数据验收"]
    probesOne --> nextOne["通过后固定完整Encoder，进入第二阶段"]
    classDef trainable fill:#e6f4ea,stroke:#398456,color:#143d25;
    classDef frozen fill:#edf0f4,stroke:#7a8797,color:#243247;
    classDef focus fill:#eee7fa,stroke:#8b62bb,color:#4b2e6d;
    class encoderOne,headsOne trainable;
    class qmapOne,probeEncoder frozen;
    class tapsOne,probesOne focus;
```

## 第二阶段：固定 Encoder，训练读取与对齐

### 连接与训练

- 固定 Qmap、完整 Encoder 和原 LLM；保留任务文字、历史与本轮环境信息。
- 训练 **Cross-Attention、输出投影和门控**，继续用三类预测任务监督。
- 若 Encoder 后增加接口 MLP，在本阶段训练、结束后固定；它与探针 MLP 是不同模块。
- 不启用 LoRA，也不用原答案的文本生成损失；保留穿过冻结主干的反向传播。

### 检查两个位置

1. **读取结果：**直接检查 Cross-Attention 经输出投影、门控后的地图注入结果。
2. **LLM 内部：**每轮取第 1 个推理 token，**仍暂定 n=1**；分别检查最后三层均值和中间几层均值。中间层范围及两者组合方式待定。

两个位置分别拟合预测头，记录信息保留程度。通过后，固定接口 MLP（如有）及全部读取参数。

```mermaid
flowchart TB
    mapsTwo["固定Qmap与完整Encoder"] --> mlpTwo["可选接口MLP：训练"]
    textTwo["任务文字、历史、本轮信息"] --> queryTwo["冻结LLM提供本层查询"]
    mlpTwo --> readTwo["Cross-Attention、输出投影、门控：训练"]
    queryTwo --> readTwo
    readTwo --> directTwo["取点A：门控后的地图注入结果"]
    directTwo --> headsTwo["三类预测头：检查信息保留"]
    readTwo --> llmTwo["冻结LLM继续处理；读取块逐层重复"]
    llmTwo --> hiddenTwo["取点B：每轮token1，n=1"]
    hiddenTwo --> meansTwo["最后三层均值／中间层均值：分别读出"]
    classDef trainable fill:#e6f4ea,stroke:#398456,color:#143d25;
    classDef frozen fill:#edf0f4,stroke:#7a8797,color:#243247;
    classDef focus fill:#eee7fa,stroke:#8b62bb,color:#4b2e6d;
    class mlpTwo,readTwo,headsTwo trainable;
    class mapsTwo,queryTwo,llmTwo frozen;
    class directTwo,hiddenTwo,meansTwo focus;
```

## 第三阶段：固定地图通路，只训练 LoRA

1. 固定 Qmap、Encoder、接口 MLP（如有）、Cross-Attention、输出投影和门控。
2. 只训练 LLM 上的 LoRA，用原任务文字与轨迹答案进行指令微调。
3. 学习输出排序、理由、动作和停止，以及如何调用地图信息。执行时由模型自己生成，探针不参与决策。

```mermaid
flowchart TB
    mapsThree["固定Qmap、Encoder与接口MLP"] --> readThree["Cross-Attention、输出投影、门控：固定"]
    textThree["任务文字、历史、本轮信息"] --> queryThree["本层输入hidden提供查询"]
    queryThree --> readThree
    readThree --> llmThree["原LLM decoder固定；读取块逐层重复"]
    loraThree["LLM内的LoRA：训练"] -.-> llmThree
    llmThree --> outputThree["原输出头固定"]
    outputThree --> answerThree["生成排序、理由、动作或停止"]
    answerThree --> lossThree["原答案的文本生成损失：只更新LoRA"]
    classDef trainable fill:#e6f4ea,stroke:#398456,color:#143d25;
    classDef frozen fill:#edf0f4,stroke:#7a8797,color:#243247;
    class loraThree trainable;
    class mapsThree,readThree,llmThree,outputThree frozen;
```

## 训练范围

| 模块 | 第一阶段独立训练 | 第二阶段 | 第三阶段 |
|---|---|---|---|
| Qmap | 固定 | 固定 | 固定 |
| 原 LLM 参数（含输出头） | 不接入 | 固定 | 固定 |
| Encoder、输入投影、角色／编号表示 | 训练 | 固定 | 固定 |
| 可选接口 MLP | 不接入 | 训练 | 固定 |
| Cross-Attention、输出投影、门控 | 不接入 | 训练 | 固定 |
| 任务头／探针 | 训练；探测时固定 Encoder | 分取点拟合 | 仅供诊断 |
| LoRA | 不启用 | 不启用 | 训练 |

## 验证与待定项

### 验证重点

- **第一阶段：**中间层与末层是否可读；线性与 MLP 分别能读出多少信息。
- **第二阶段：**读取结果与 LLM 内部是否保留信息；固定文字、改变地图，检查预测是否随之变化。
- **第三阶段：**自主执行的排序、动作、到达和正确停止，重点检查寻路、新目标与新任务。

读出成功、信息进入主干、实际用于任务，分别由三个阶段检验。前两阶段若接触某类留出任务，须单列曝光，不能继续算作完整未见的新任务。

### 实现前确认

1. Encoder 初始化来源、中间层集合、层均值的组合方式，以及接口 MLP 是否启用。
2. 预测头的候选槽位、排序／分类损失及并列处理。
3. token1 的索引与输入方式，避免答案开头泄露标签；LoRA 插入位置、权重与预算维护在配置中。
