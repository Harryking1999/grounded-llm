# 地图特征的语义对齐与利用

**研究问题：地图特征能否通过 Encoder 抽象、对齐到 LLM 的语义空间，在传递中保留关键任务信息，并被 LLM 用于判断和行动？**

状态：设计阶段，尚未实现或排队。现有架构见[地图编码设计](DESIGN.md)，当前成绩见[结果报告](results/report.md)。

## 沿信息流控制变量

主线是 **地图向量 → Encoder 抽象特征 → LLM 语义表示 → 判断与行动**。三阶段分别固定上游、改变当前环节，定位信息是在抽象、对齐还是调用时出现问题。

| 阶段 | 固定什么 | 只训练什么 | 在哪里验收 |
|---|---|---|---|
| 1．抽象后保留信息 | Qmap；不接 LLM | Encoder 与任务头 | Encoder 最终输出 |
| 2．对齐到 LLM 语义空间 | Qmap、完整 Encoder、原 LLM 参数 | 读取接口与任务头 | LLM 内部表示 |
| 3．利用对齐后的信息 | 完整地图通路、原 LLM 参数 | LoRA | 自主生成的判断、动作与停止 |

各阶段复用同一批物理轨迹与地图条件。前两阶段用相同的关系标签，第三阶段用原有轨迹答案；诊断探针单独拟合，比较时固定被测模块。

## 共用数据与三个预测任务

- 沿用现有多任务数据、已采用 Qmap、候选编号及训练／留出划分。
- 三类预测头分别判断：**是否到达、选哪个候选、候选如何排序**。
- 到达标签由环境精确判断；编号和排序沿用地图标签。保留并列最优，过桥选动作仍计入实际耗时。
- 三个头指三类任务。候选输出按最大槽位数设置，屏蔽无效槽位；可为每个候选输出分数并学习排序。排序／对比学习式损失与分类输出形式在实现时确定。

## 第一阶段：Encoder 抽象后是否保留信息

### 连接与训练

- 只接 **Qmap → Encoder 最终输出 → 三类预测头**，不接 LLM 或 Cross-Attention。
- Encoder 只取最终槽位特征，分别用**线性层和小 MLP**读出三类关系。
- 独立训练时固定 Qmap，只更新 Encoder 及任务头。

### 探测验收

- 固定 Encoder，另拟合线性／MLP 探针，检查留出数据上的读出能力。
- 训练头成绩与冻结后的探测成绩分开记录；线性和 MLP 结果也分别报告。
- 通过后，固定完整 Encoder，包括输入投影、角色／编号表示。此阶段确认抽象特征保留了关系，语义对齐的验收放在第二阶段。

```mermaid
flowchart TB
    statesOne["当前、目标、全部合法后继"] --> qmapOne["Qmap：固定"]
    qmapOne --> encoderOne["Encoder及输入投影、角色／编号：独立训练"]
    encoderOne --> outputOne["唯一取点：Encoder最终槽位特征z"]
    outputOne --> goalOne["是否到达"]
    outputOne --> actionOne["候选编号"]
    outputOne --> rankingOne["候选排序"]
    classDef trainable fill:#e6f4ea,stroke:#398456,color:#143d25;
    classDef frozen fill:#edf0f4,stroke:#7a8797,color:#243247;
    classDef focus fill:#eee7fa,stroke:#8b62bb,color:#4b2e6d;
    class encoderOne,goalOne,actionOne,rankingOne trainable;
    class qmapOne frozen;
    class outputOne focus;
```

## 第二阶段：对齐到 LLM 语义空间时是否保留信息

### 连接与训练

- 固定 Qmap、完整 Encoder 和原 LLM；保留任务文字、历史推理与本轮环境信息，历史部分沿用 teacher forcing。
- 训练 **Cross-Attention、输出投影和门控**，继续用三类预测任务监督。
- 若 Encoder 后增加接口 MLP，在本阶段训练、结束后固定；它与探针 MLP 是不同模块。
- 不启用 LoRA，也不用原答案的文本生成损失；保留穿过冻结主干的反向传播。

### 信息怎样进入主干

LLM 本层表示提供查询；地图记忆提供读取内容。读取结果经输出投影、门控形成增量，再与原表示相加，送入原 decoder：

`Δh_l = tanh(g_l) × W_o × CrossAttn(Query(h_l), K, V)`

`h'_l = h_l + Δh_l → 原 decoder → h_(l+1)`

这里保留原表示的残差通路。K/V 按所选架构由地图特征／地址构造，上述读取块在各接入层重复。

### 监督位置

- 每轮地图信息注入后，只在 **LLM 内部第 1 个推理 token** 的表示上接三类预测头，**仍暂定 n=1**。
- 分别检查 LLM 中间几层均值与最后三层均值；层范围及组合方式待定。

三类关系标签的监督通过冻结的 LLM 反传，训练读取接口，使地图信息进入 LLM 的内部表示。验收时固定接口，单独拟合探针。通过后固定全部读取参数。

```mermaid
flowchart TB
    mapsTwo["Qmap、Encoder最终输出：固定"] --> mlpTwo["可选接口MLP：训练"]
    mlpTwo --> memoryTwo["地图记忆M：特征与地址"]
    textTwo["任务文字与历史，经LLM前层"] --> hiddenTwo["本层表示h_l"]
    hiddenTwo -->|"查询Q"| readTwo["Cross-Attention：训练"]
    memoryTwo -->|"按所选条件构造K/V"| readTwo
    readTwo --> outputTwo["输出投影Wo：训练"]
    outputTwo --> gateTwo["门控g：训练"]
    gateTwo --> deltaTwo["地图注入量Δh_l"]
    hiddenTwo -->|"残差旁路"| addTwo(("＋"))
    deltaTwo --> addTwo
    addTwo --> decoderTwo["原decoder：固定"]
    decoderTwo --> laterTwo["h_l+1；后续接入层重复"]
    laterTwo --> tokenTwo["LLM token1表示，n=1"]
    tokenTwo --> meansTwo["中间层均值／最后三层均值，分别接三类head"]
    classDef trainable fill:#e6f4ea,stroke:#398456,color:#143d25;
    classDef frozen fill:#edf0f4,stroke:#7a8797,color:#243247;
    classDef focus fill:#eee7fa,stroke:#8b62bb,color:#4b2e6d;
    class mlpTwo,readTwo,outputTwo,gateTwo trainable;
    class mapsTwo,decoderTwo frozen;
    class tokenTwo,meansTwo focus;
```

## 第三阶段：LLM 能否利用对齐后的信息

1. 固定 Qmap、Encoder、接口 MLP（如有）、Cross-Attention、输出投影和门控。
2. 只训练 LLM 上的 LoRA，用原任务文字与轨迹答案进行指令微调。
3. 学习输出排序、理由、动作和停止，以及如何调用地图信息。执行时由模型自己生成，探针不参与决策。

固定的是参数。LLM 查询、地图注入量和后续表示仍会随输入变化，读取与残差接法沿用第二阶段。

```mermaid
flowchart TB
    mapsThree["固定Qmap、Encoder与接口MLP"] --> readThree["Cross-Attention、输出投影、门控：固定"]
    textThree["任务文字、历史、本轮信息"] --> hiddenThree["本层表示h_l"]
    hiddenThree -->|"查询Q"| readThree
    readThree --> deltaThree["门控后的地图增量Δh_l"]
    hiddenThree -->|"残差旁路"| addThree(("＋"))
    deltaThree --> addThree
    addThree --> llmThree["原LLM decoder固定；读取块逐层重复"]
    loraThree["LLM内的LoRA：训练"] -.-> llmThree
    llmThree --> outputThree["原输出头固定"]
    outputThree --> answerThree["生成排序、理由、动作或停止"]
    answerThree --> lossThree["原答案的文本生成损失：只更新LoRA"]
    classDef trainable fill:#e6f4ea,stroke:#398456,color:#143d25;
    classDef frozen fill:#edf0f4,stroke:#7a8797,color:#243247;
    class loraThree trainable;
    class mapsThree,readThree,llmThree,outputThree frozen;
```

## 验证与待定项

### 验证重点

- **抽象：**在留出数据上，用线性与 MLP 检查 Encoder 最终输出是否保留三类关系。
- **对齐：**在 Encoder、LLM 都固定的条件下，检查 LLM 内部能否读出相同关系，与第一阶段的读出结果对照。
- **利用：**检查自主执行的排序、动作、到达和正确停止；同一文字下关闭／替换地图，检验判断和行动是否依赖地图信息。重点检查寻路、新目标与新任务。

读出成功、信息进入主干、实际用于任务，分别由三个阶段检验。前两阶段若接触某类留出任务，须单列曝光，不能继续算作完整未见的新任务。

### 实现前确认

1. Encoder 初始化来源；第二阶段的 LLM 中间层集合、层均值组合方式；接口 MLP 是否启用。
2. 预测头的候选槽位、排序／分类损失及并列处理。
3. token1 的索引与输入方式，避免答案开头泄露标签；LoRA 插入位置、权重与预算维护在配置中。
