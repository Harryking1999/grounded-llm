# 分析 1　地图学到了什么，怎样把它交给 LLM

[返回总目录](README.md) · [接口读出与开放问答](04-three-stages.md#qa)

<a id="geometry"></a>

## 1.1 地图几何、真值与单独求解能力

**V3 同题结果。** [冻结清单](../../experiments/map_encoder_sft/configs/stage0_release_v3.json)的 11 张图在 1,375 道真实题上贪心到达 1,367 题。固定旧 Exercise2 换入 V3 后自主完成 1,312 题。[分任务与停止协议](../../experiments/map_encoder_sft/results/exercise_random.md#固定-v3-八任务终测)。下表分任务验收、104 题与 1,306/1,375 的旧图工具对照均按各自历史条件解读。

**怎样做。** 每个任务先固定物理图／布局、Qmap 权重、目标坐标变换、距离函数、题集和步数上限。环境给出状态、合法动作和后继，精确求解器给出状态到目标的真实最短步数或成本；Qmap 给出向量距离。保存同一对起终点的两种值。按任务、ID／换目标／换图／换规模分组算 Spearman ρ 和 Pearson r；报告有效对数、不可达数及并列，绘制原始距离散点。若要主张成正比，还要看拟合斜率、截距和按真距离的残差。UMAP 或 t-SNE 从冻结的 Qmap 状态向量取点，标出目标、真实距离或路径；相关性始终在原始高维空间计算。[任务合同](../../tasks/QMAP_METHOD.md) · [StateEncoder 与 distance](../../grounded_llm/core/qmap/model.py) · [环境状态、转移与精确距离](../../grounded_llm/tasks/state_graph_sft.py)

**地图怎样解题。** 从同一起点出发，每步选到目标估计距离最小的合法后继，带权策略按合同加即时成本；固定并列规则和动作预算，记录环境首次到达、成本最优、循环与耗尽。贪心是可复现的参考策略，分支并列、近似距离误差和循环会改变到达数。模型若用不同选路，成绩可以高于贪心。已归档同题贪心实现（本地 `runs/main1_1130/audit_greedy_text_tool.py`） · 1,375 题的成败与重复状态（本地 `runs/main1_1130/audit_1203/mechanism/exercise_final_greedy.json`）

| 任务 | 首先核对什么 | 已有地图验收示例（各行题集不同） | 回代码与证据 |
|---|---|---|---|
| 积木 `blocks` | 形状集、清空／指定目标、异或输入；原有向最大差与对称 L∞ 分开 | 对称候选清空 940/1,000，另一非空目标组 418/453 | [精确规则](../../grounded_llm/tasks/blocks/oracle.py) · [地图验收](../../experiments/blocks_distance_map/results/blocks12_joint_report.md) |
| 二阶魔方 `cube2` | 六个动作；相对目标变换后复原 | 固定目标遍历 3,674,160 个状态，到达 96.40% | [状态转移](../../grounded_llm/tasks/cube2/environment.py) · [结果](../../experiments/cube2_qmap/results/report.md) |
| 寻路 `path` | 图拓扑与权重成对；运行时纯 Q 选合法后继 | 四图各自最差距离组到达率 90.63%–93.75% | [图与最短距离](../../grounded_llm/tasks/path/environment.py) · [结果](../../experiments/path_qmap/results/report.md) |
| 过桥 `bridge` | 人数、人员时间、手电侧、即时耗时；区分最少步和最短总时间 | 五人全员过桥 119/128，六人 127/128 | [地图执行](../../grounded_llm/tasks/bridge/qmap.py) · [结果](../../experiments/new_tasks_qmap/results/bridge/report.md) |
| 八数码 `puzzle8` | 可解分量、目标空格位置及归一化 | 角／边／中三类目标各 181,439 个非终点起点，到达 98.94%／98.34%／95.90% | [环境](../../grounded_llm/tasks/puzzle8/environment.py) · [结果](../../experiments/puzzle8_qmap/results/report.md) |
| 棋子交换 `token_swapping` | 原树或第二棵十顶点树、目标相对编号、对应地图 | 两树目标相对 L∞ 均在各自全部非目标相对排列到达；分别有 294／258 个未走最短路径 | [目标相对读取](../../grounded_llm/tasks/token_swapping/qmap.py) · [分树验收](../../experiments/new_tasks_qmap/results/token_swapping/report.md) |
| 移车 `rush_hour` | 固定车辆布局、完整终局。熟悉布局留新起终点与新布局需分别报 | 熟悉布局的留关系、留目标各 1,024/1,024 | [环境](../../grounded_llm/tasks/rush_hour/environment.py) · [结果](../../experiments/new_tasks_qmap/results/rush_hour/report.md) |
| 21／24 点 `game24` | 有理数多重集、目标、是否仍可达；第一步保解与全程完成分判 | 5,500 步对称候选四数到 21 为 185/185，到 24 为 197/197；两步中间目标测试 348/420 | [精确求解](../../grounded_llm/tasks/game24/solve.py) · [地图版本与结果](../../experiments/new_tasks_qmap/results/game24/report.md) |

**可填范围。** 各任务默认采用信息在各自 `Qmap/selection.json`；主实验数据实际用图以该批 registry 为准，例如旧六任务批次的算术条目为 `rank_repeat.pt`。八任务各自的验收佐证地图能力；表 1.1 的正式横排仍需用同一批终测查询算真实距离与相关性，并与同题贪心结果对齐。推箱子、汉诺塔另有项目资料，论文规划的八项固定如上。[任务与 selection 入口](../../tasks/README.md) · [候选地图验收](../../tasks/QMAP_INVENTORY.md) · 实际冻结地图注册表（本地 `runs/main1_1130/audit_1203/map_registry.json`）

**查旧图的训练代码。** 积木的联合图采样、训练和固定题验收由 [积木实验入口](../../experiments/blocks_distance_map/README.md) 串起。魔方的相对目标训练从 [fixed_goal.py](../../experiments/cube2_qmap/src/fixed_goal.py) 进入，寻路和八数码分别从 [寻路 run.py](../../experiments/path_qmap/src/run.py)、[八数码 run.py](../../experiments/puzzle8_qmap/src/run.py) 进入。过桥、移车、棋子交换和算术共用 [run.py 命令分流](../../experiments/new_tasks_qmap/src/run.py)，完整状态对训练在 [relations.py](../../experiments/new_tasks_qmap/src/relations.py)，对应任务的采样、编码和目标处理在 [任务实现目录](../../grounded_llm/tasks)。

<a id="cml"></a>

## 1.2 用 CML 和 GCML 检查建图方法的差别

| 条件 | 地图如何学，如何用 | 已有实现与待补工作 |
|---|---|---|
| CML 单次贪心 | 用真实一步转移学习 Q/V，使后继接近当前 Q 加动作 V；按目标方向对合法动作排序 | `local_update`、`gradient_update`、`geometry` 有随机图实现。分别记录线性更新规则、维度和贪心解码。[固定图 CML](../../experiments/cml_map_scaling/src/core.py) |
| GCML 20 次采样 | 从同一受训地图、同一起点按 GCML 采样协议进行 20 次尝试；记轨迹深度、选择候选轨迹所用的信息、一次成绩与 20 次汇总 | 原论文任务设定与本地早期结果可查。复杂任务需落实对应观察和动作表示、采样器、候选轨迹选择及预算；登记实际使用的实现。[既有任务梳理](../../docs/GCML_TASKS.md) |
| Qmap 单次贪心 | 每个任务独立学习编码与有监督距离／候选排序，执行使用环境真实后继的 Q 距离 | 复用 1.1 的地图、冻结权重及同题回放，登记额外使用的最短路监督。[Qmap 方法](../../tasks/QMAP_METHOD.md) |

规划的五列是寻路、积木、二阶魔方、八数码、24 点。每列对齐任务版本、题号、动作集合、终止与步数；同表标明每种方法可见的转移、监督、真实后继、搜索次数与总环境调用。每个单元格给正确到达／总题数，能算最优成本时附最优率。比较同时改变了监督、模型和推理预算，解释中应注明这些因素。已有随机图示例中，256 节点、局部更新 128 维的余弦选择器到达率为 60.45%，且随规模、维度而变。它不能填作指定 256 节点 Qmap 题集的对照。五任务三方法的共同验收待补。[随机图的设置和结果](../../experiments/cml_map_scaling/archive/docs/results/report.md)

<a id="tool"></a>

## 1.3a 地图贪心、文字工具和双向量

固定题号、地图版本、起点、动作重排与最大步数。同一个合法后继集合可以有以下读法。按方法记录**人工预计算了什么、八任务／四盲测完成或到达、每步新增的地图 token，以及可回答的问法**。

| 给决策者的信息 | 怎样做 | 当前可用证据 |
|---|---|---|
| 贪心，无 LLM | 程序直接选地图首项，环境判到达 | 旧图回放在 104 题到达 102，在 1,375 题到达 1,306。同题验证（本地 `runs/main1_1130/audit_1203/mechanism/exercise_final_greedy.json`） |
| Raw Map-to-Text | 把当前、目标及所有后继 128 维坐标写成文字；提示说明 L∞，让 LLM 自行比较 | 未训 Qwen2.5-1.5B 到达 2/104；18 题首轮超过上下文。该分母包含这些题。协议（本地 `runs/text_map_probe_1201/protocol_both.json`） · 原始汇总（本地 `runs/text_map_probe_1201/summary.json`） |
| 未训文字 Top-1 | 程序只给一个最近合法 ID，LLM 生成执行编号；并列规则固定 | 规划点名 4B、7B、32B。现成 104 题 Strict 提供的是**已排好的编号序列**；实际底座含 Qwen2.5-7B、Qwen3-32B。仅首项版和 4B 的同题证据待补；模型名以权重标识为准。[文字生成入口](../../experiments/map_encoder_sft/src/text_tool_protocol.py) · Strict 原始对照（本地 `runs/text_map_probe_1201/strict_follow/comparison104.json`） |
| 已训文字排序（已有额外参照） | `exercise2_text_rank_lora` 用 50,000 条阶段三合成轨迹；每轮 12,500 步，在 1,250 道合成开发题按到达选第 1 轮，回答单个 ID | 104 题到达 102，独立八任务到达 1,306/1,375，13,078/13,078 步命中排序首项。此组与相同工具直接贪心的逐题到达标签全同。[训练与 rollout](../../experiments/map_encoder_sft/src/text_tool_sft.py) · 104 题（本地 `runs/main1_1130/audit_1203/part3_probe104.json`） · 1,375 题（本地 `runs/main1_1130/audit_1203/part3_exercise_final.json`） |
| 已训文字 Top-1 ／ Full-Distance | 1.5B 同款 Exercise 轨迹与 LoRA，分别只给首项 ID、或按本轮 ID 给所有后继到目标的**数值距离**。锁定数字精度，Full 版勿把答案预先排到首位 | 现行 `text_tool_sft.rollout` 固定调用 `rank`。须增加相应文字渲染，并让训练、开发、终测使用同一版本；保留相同轨迹、训练预算、合成选点与停止规则。四盲测同训结果待补。[原格式](../../experiments/map_encoder_sft/src/text_tool_sft.py) · 已有数值距离小实验（本地 `runs/weak_map_sampling_1201/size_text_control.py`） |
| 1.5B／1.7B 双向量 | 环境提供后继向量，训练时 A 受最近动作监督、B 受集合和排序监督，推理时用两个投影位置读取地图 | 历史 1.5B Exercise 2 到达且正确停止 1,340/1,375。已训文字的 1,306 指环境到达；比较时另取向量组到达字段。1.7B 和严格四盲测待补。[接口](../../grounded_llm/core/reader/map_tokens.py) · 历史同题对照（本地 `runs/main1_1130/audit_1203/实验执行审计.md`） |

**同一文字协议的模型规模对照。** 在 104 道 Strict 排序文本题上，未训 1.5B、7B、32B 分别到达 47、89、100 题，首步命中排序首项 54、78、101 次；已训 1.5B 达到 102 题，首步命中 104 次。这里的输入已经给出全体合法动作的次序。原版和 Strict 版的提示不同，复核时按协议取数。104 题对照汇总（本地 `runs/main1_1130/audit_1203/实验执行审计.md`）

<a id="sampling"></a>

## 1.3b 距离概率、弱地图采样与分支数

**一、软概率校准。** 附图横轴为后继到目标的绝对 L∞ 距离，纵轴为候选被选概率，阴影为按起点 bootstrap 的 95% 区间。八数码 125、寻路 125、棋子交换 128、二阶魔方 109 个起点，共 487 局、2,503 个合法候选。向量 1.5B 与未训距离文字 1.5B／7B／32B 共用地图。文字组按“合法编号后跟终止符”的概率归一，向量组按可解析回复汇总动作概率。另有减去本局最近距离的相对距离图。32B 和向量组在多项任务的绝对距离曲线上接近，差异随任务和分箱变化。附件对应绝对距离图（本地 `runs/weak_map_sampling_1201/size_text_results/distance_gap/absolute_distance.png`） · 分箱和区间数值（本地 `runs/weak_map_sampling_1201/size_text_results/distance_gap/statistics.json`） · [飞书分析](https://zcnhpsd26tyi.feishu.cn/wiki/TImqw9CekiLXvxkIGNHcwGkfnub)

为填 KL／Spearman 行，逐局在相同合法集合上构造参考分布 `q(a) ∝ exp(−d(a)/T)`，温度只在开发集定。算 KL(q‖p)、秩相关及有效局数，说明零概率、并列与全平局处理；先按局算再按任务汇总。q 是**地图策略的参照分布**，环境可另判该行动是否最优。配对比较只给首项、给距离的已训模型及双向量，输出分布外的生成质量另外记录。现有成对顺序一致率和分箱曲线各有定义，不能直接记入 KL 栏。全合法集 softmax（本地 `runs/weak_map_sampling_1201/all_legal_softmax.py`） · 已有概率分析（本地 `runs/weak_map_sampling_1201/plot_distance_preference.py`）

**二、不完美地图上的 Pass@k。** 固定同一弱权重或相同噪声实例、种子和起点，各方法从头独立采样完整轨迹，最多 32 步；每题前 k 次中至少一次达到同一成功标准计 1。逐任务列 k=1、5、10 以及总步数，区分程序直接 softmax、模型温度采样和确定性贪心。保留到达与自主完成两套字段。现有四任务 **Pass@8 的到达数**如下；要报 k=10 至少还要有十条独立尝试。比较温度时区分默认 T=1 和开发选温。采样设置与原表（本地 `runs/weak_map_sampling_1201/size_text_results/distance_gap/report.md`） · 单独调温对照（本地 `runs/weak_map_sampling_1201/neural_geometry_results/action_temperature_report.md`）

| 任务 | 向量 1.5B | 距离文字 1.5B / 7B / 32B | 距离 softmax |
|---|---:|---:|---:|
| 八数码 /125 | 117 | 0 / 114 / 98 | 121 |
| 寻路 /125 | 79 | 18 / 103 / 117 | 123 |
| 棋子交换 /128 | 122 | 0 / 121 / 124 | 128 |
| 二阶魔方 /109 | 90 | 0 / 103 / 95 | 109 |

**三、候选数 N 的外推。** 规划指定 N=5、20、50。在留出图生成精确分支数的状态，匹配最近距离差、并列比例、轨迹长度；记录训练覆盖过的 N，只有超出训练覆盖才标规模 OOD。按 N 比较单步首项命中、整题完成、地图新增 token、整个输入 token 和每步延迟（固定硬件／batch，分别计地图编码与 LLM）。双向量固定占两个标记位置，合法动作表、候选编码和执行时间仍随 N 变化；Top-1 是短文本，Full-Distance 需列 N 个数，Raw 需列约 128×N 个数。严格同模型同预算三档结果待补。[生成图与连边](../../experiments/map_encoder_sft/src/exercise_generate.py) · [每步向量写入](../../grounded_llm/core/reader/map_tokens.py)
