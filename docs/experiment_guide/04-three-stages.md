# 分析 2　逐层检查编码、语言读出与连续执行

[返回总目录](README.md) · [主实验二的严格盲测条件](02-transfer.md#blind)

三个阶段分别产生不同的可检验输出：训练头直接读出的关系、冻结 LLM 自己生成的答案、环境回放后得到的整题成绩。沿着一题追最直观。算术题 `game24_big_ood_0046` 当前为 −8 和 32，目标 24；当轮编号 6 对应相加。模型先报最近合法动作，再生成 `<action>6</action>`。环境执行后才产生下一轮目标匹配信号，模型还需生成 `<done/>` 才算自主完成。[该题原始提示、回答与权重入口](../../experiments/map_encoder_sft/results/two_vector_architecture.md)

[四参考 V3 与随机图的实际输入和验收](../../experiments/map_encoder_sft/results/three_stage_evidence.md#v3-严格-44) · [合成选点与信息边界](02-transfer.md#blind)。以下以历史模型演示三个阶段，真实题的历史选点规则只适用于对应批次。

### 沿一组权重找到三个训练入口

从 [条件矩阵](../../experiments/map_encoder_sft/configs/relation_parallel_20261112/matrix.json) 展开 `exercise_density`，取 `stages` 的三个条件。运行目录中的展开配置还会绑定本组数据和实际前置权重。换组时先核对这三个来源。

| 阶段条件 | 训练入口 | 交给下一环节的内容 |
|---|---|---|
| `paired_two_vectors_legal` | [three_stage.train_stage](../../experiments/map_encoder_sft/src/three_stage.py) | 阶段一 Encoder、A/B 和读出头。验收时直接读取各头 |
| `labeled_legal_action_first` | [sequence_ranking.training / evaluate](../../experiments/map_encoder_sft/src/sequence_ranking.py) | 加载本组阶段一，固定后训练 A/B 投影。单步评测保留生成文本、首项命中及输出长度对应的 NDCG |
| `labeled_lora_legal_first` | [execution_sft.training / rollout](../../experiments/map_encoder_sft/src/execution_sft.py) | 加载本组阶段二接口，训练格式 LoRA。用开发题选定权重后读取独立测试的 `cases.jsonl`、`metrics.json` 或分组汇总 `result.json` |

<a id="encoder"></a>

## 2.1 阶段一　共享 Encoder 里能读出什么

**输入与监督。** 阶段 0 的任务 Qmap 冻结。输入同一查询的当前、目标及各合法后继向量、角色和动作 ID，读出头不能直接看环境最短路答案。四层共享 Encoder 输出两个各 1,024 维的向量。A 预测已到达／未到达、最近合法动作，B 预测合法 ID 集合和包括当前状态的距离顺序。并列最近按允许集合判；只在合法编号中取最大与在整个输出空间自由选要分开记录。[编码与训练头 TwoVectorEncoder／TwoVectorHeads](../../grounded_llm/core/reader/map_heads.py) · [标签、比较对与槽位乱序](../../grounded_llm/tasks/map_relations.py) · [阶段一训练与评估](../../experiments/map_encoder_sft/src/three_stage.py)

| 五任务历史验收 | ID | 已见任务新条件 | 整类留出 |
|---|---:|---:|---:|
| A 到达判断 | 500/500（开发） | — | — |
| A 在合法集合内选最近动作 | 1,963/1,995 | 610/625 | 642/750 |
| B 由预测集合选排序首项 | 1,942/1,995 | 613/625 | 711/750 |
| B 合法集合整题全对 | 1,621/1,995 | 498/625 | 238/750 |

B 的目标包含多个编号，首项命中仍可伴随集合漏报／多报。棋子交换另一次 A 修复使同一批题的自由首选表外数从 145/250 降到 0/250；这项改善只发生在直接读出。将修复 A 接回旧投影与 LoRA，反而由 245 题完成降到 237 题。[阶段一读出表](../../experiments/map_encoder_sft/results/two_vector_architecture.md) · [分阶段替换](../../experiments/map_encoder_sft/results/three_stage_evidence.md)

**4+4 新表怎么验。** 在合成留出图、四参考、四盲测三栏分别报 A 到达、并列最近命中，B 首项、合法集合全对及首选越界；记录每格分子分母。真实盲测上的读出在权重冻结后一次测量。按候选数、最小距离差分层，避免模型仅靠候选数区分任务。

**共享隐空间图与探针（待补）。** 固定阶段一 checkpoint，分别保存合成图和八个任务的 `vecA/vecB`，附任务、图、到达、候选数、最近差、名次和可用的真步数。A、B 分别在统一采样和同一投影中做 UMAP，按任务及关系标签各着色一次。CKA 比较要有对应的样本轴，例如先按匹配的关系条件建等长刺激集、记录每一行如何配对；对互不对应的随机状态直接拼矩阵没有可解释的配对关系。线性探针按图／起终点划分拟合和留出集，预测距离差、名次、步数，并与随机初始化或乱标签对照。现有算术专用线性头、固定六任务局部探针只支持各自范围。需补统一特征导出、配对清单、九组来源的图与 CKA 矩阵。[向量提取方法](../../grounded_llm/core/reader/map_heads.py) · [现有诊断读出](../../experiments/map_encoder_sft/src/relation_probes.py) · 历史局部探针结果（本地 `runs/main1_1130/audit_1203/encoder_readouts.json`）

<a id="qa"></a>

## 2.2 阶段二　冻结的 LLM 能用什么语言读出地图

1. **装配。** 加载已固定的 Encoder。A、B 各经独立投影写入对应语言位置，主结果采用每层写回。冻结 Qmap、Encoder 和 LLM 基座，只训两个投影，此阶段不挂执行 LoRA。核对保留的两个 token ID 是否与底座模板一致。[投影与逐层写入](../../grounded_llm/core/reader/map_tokens.py) · [装配](../../grounded_llm/core/sft/modeling.py)
2. **固定问法。** `MapTokenAlignment` 以三条排序对一条到达题混合训练。`ArrivalQuestions.sample` 对终点／非终点构造配对，训练从前三种措辞取，验证使用第四种。首项题对照本轮并列最近集合，排序题记录 NDCG 的截断长度及整列全对，另外报格式和非法 ID。[混合与题面](../../grounded_llm/tasks/map_token_alignment.py) · [训练、生成与排序计分](../../experiments/map_encoder_sft/src/sequence_ranking.py)
3. **已有结果。** 五任务版到达问答 500/500。合法首项在 1,995 道开发题上命中 1,930（96.74%），NDCG@1 为 0.9786。附件把约 0.979 放在“全排序”行，但本组只评首项。全／截断排序需取匹配的输出与指标，例如另一组双向量每层写回、前 32 项监督在 ID 上首项 1,842/1,995、NDCG 0.9457。[11 月 24 日汇报](https://zcnhpsd26tyi.feishu.cn/wiki/F6bJwmtfHivSsckQ17vc8vHFnee) · [按输出长度拆开的原表](../../experiments/map_encoder_sft/results/two_vector_architecture.md)

| 增补问答 | 怎样造题、怎样判 | 可复用处与缺口 |
|---|---|---|
| 未见自然语言问法 | 留出完整措辞族，在同一图同一状态换表达；统计与原问法成对的正确、翻转、拒答 | 已有 `heldout_prompt` 与模板索引；新 4+4 广义复述集、答卷待补。[已有模板选择](../../grounded_llm/tasks/map_relations.py) |
| 两两比较、次优、最差 | 指定本轮合法的两个 ID 或问排序中的次优／最远。依地图距离分组，预先规定并列的可接受答案；对编号重排后的同题检查一致性 | `comparison_pair`、`best_runner_up` 已有构题逻辑；需要新接口下各问型独立成绩与非首项样本。[关系构题](../../grounded_llm/tasks/map_relations.py) |
| 开放解释／对话 | 在固定阶段二接口上卸载阶段三 LoRA。保留原题、原回答、追问和参考事实；先判引用动作、相对远近、是否到达，再按预定规则判解释是否与图一致 | 格式化首项成绩支持固定问答。开放解释的题库、裁判或人工标注、一致性和定量结果待补。[原始题面示例](../../experiments/map_encoder_sft/results/two_vector_architecture.md) |

<a id="execution"></a>

## 2.3 阶段三　读图能否转化为整题完成

固定阶段二投影和 Encoder，真实任务或合成环境提供完整交互轨迹，只训练格式 LoRA。每步根据环境返回的状态和合法动作表重算 A/B；执行编号必须能解析且在表内，环境到达后模型还需报停。对同一题保留整段答卷，可区分选错动作、表外编号、到了未停及超 32 步。范围条件在 `training_scope` 组；按组复查 `scope.json`、`selected_epoch.json`、逐轮开发指标及独立答卷。实际远端目录随组有所不同。[Scope 的真实任务采样](../../experiments/map_encoder_sft/src/training_scope.py) · [连续执行](../../experiments/map_encoder_sft/src/execution_sft.py) · [结果文件位置](../../experiments/map_encoder_sft/results/three_stage_evidence.md)

### 表 2.3a　训练范围

同一批 1,375 题，每组从自身训练范围独立走完所需阶段。任务数量和组合都可能改变难度，比较时还可取双方共同留出的任务。历史各组的“小 OOD／大 OOD”依该组训练任务重算。下列总分使用同样的题目权重。[逐任务分数、开发题构成及选点](../../experiments/map_encoder_sft/results/three_stage_evidence.md)

| 历史训练范围 | 独立整题完成 | 检查重点 |
|---|---:|---|
| 仅积木 | 783/1,375（56.9%） | 积木自身 123/125，魔方 0/125 |
| 积木、过桥、魔方 | 1,196/1,375（87.0%） | 八数码留出 |
| 积木、过桥、八数码 | 1,260/1,375（91.6%） | 与上一行同为三项，训练组合不同 |
| 原五任务／含移车的另一组五任务 | 1,309／1,303，各 /1,375 | 后一组以移车替换寻路，留出任务也随之变化 |
| 七任务 | 1,335/1,375（97.1%） | 只留棋子交换，223/250 |
| Exercise 1，`exercise_precision` | 1,323/1,375（96.2%） | 成对近邻，第 3 轮 |
| Exercise 2，`exercise_density` | 1,340/1,375（97.5%） | 密集近邻，第 2 轮 |
| 四参考 V3 与 Exercise-Random | 待补 | 各自合成选点，单列四留出结果。四参考组使用积木局部几何 |

历史两种合成练习共用阶段二、三训练数据，差异集中于阶段一。密集版增加近邻竞争，成对版构造最近候选互换的图对。两组使用真实来源信息的位置见主实验二。[密集构图](../../experiments/map_encoder_sft/src/exercise_density.py) · [成对构图](../../experiments/map_encoder_sft/src/exercise_precision.py) · [4+4 数据边界](02-transfer.md#blind)

**97.5% 具体来自哪些任务？** Exercise 2 在积木、二阶魔方、寻路、过桥、八数码分别完成 124、125、124、125、123 题（各 125 题），在棋子交换、移车、21／24 点分别完成 225、248、246 题（各 250 题）。据此可逐项还原总分，也能看到 35 道失败中有 25 道来自棋子交换。[八任务原表](../../experiments/map_encoder_sft/results/three_stage_evidence.md)

### 表 2.3b　同一任务换条件

固定原五任务模型及接口，使用与训练查询分离的目标、图或规模。每项 125 题，以下为正确完成题数。换新寻路图时还要换该图独立训练的 Qmap。4+4 新版需对完全相同题号重测，并按新模型实际接触情况标注参考或盲测。[三阶段逐任务数据](../../experiments/map_encoder_sft/results/three_stage_evidence.md)

| 小 OOD 条件 | 3B 文本 LoRA | 7B 文本 LoRA | 1.5B 双向量 |
|---|---:|---:|---:|
| 积木，12 块局部目标 | 0 | 14 | 125 |
| 二阶魔方，换目标 | 0 | 0 | 114 |
| 八数码，换目标 | 0 | 0 | 121 |
| 寻路，换图 | 118 | 114 | 124 |
| 过桥，六人 | 103 | 119 | 124 |
| 合计 /625 | 221（35.4%） | 247（39.5%） | 608（97.3%） |

### 表 2.3c　固定语言模型，单任务内更换 Qmap

成对近邻组固定阶段三第 3 轮，把棋子交换原树的地图替换为目标相对 L∞ 版本；保持模型、题号、动作编号规则、裁判和步数上限一致。原树回原位／任意目标各 125 题，旧图分别完成 112／106，新图 124／121。配对看有 31 题由败转胜、4 题由胜转败，净增 27，合计 **218→245/250（+10.8 个百分点）**。同一批八任务合计由 1,323 变为 1,350。七任务组另一次同题换图是 223→247/250，两条证据的上游模型不同。换图原始结果与 checkpoint（本地 `runs/token_llm_retest_1129/exercise_precision_final.json`） · [地图采用记录](../../tasks/token_swapping/Qmap/selection.json) · [七任务复测](../../experiments/map_encoder_sft/results/three_stage_evidence.md)

附件可选再做一次魔方或移车换图。应先取得同一物理任务、不同质量的两个兼容 checkpoint，再复用固定模型与题单；除总分外列获益／退步题。已有算术换图是另一个有价值的对照，但多为阶段一、二和四数小样本，需按其原条件引用。[算术换图与阶段差异](../../experiments/map_encoder_sft/results/three_stage_evidence.md)
