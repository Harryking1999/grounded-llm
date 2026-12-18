# Qmap：共享方法与任务外壳

每个任务用 Q 编码器把状态变为向量，从向量距离读取后继到目标的排序。主实验从[任务总览](README.md)和各任务 `selection.json` 的 `main_experiments` 进入[冻结 V3 清单](../experiments/map_encoder_sft/configs/stage0_release_v3.json)。 本页说明方法与实现，不维护实验时间线。

## 共享接口与职责

| 层次 | 共享部分 | 任务负责的部分 |
|---|---|---|
| 环境 | 返回真实状态、合法动作及真实后继 | 规则、状态验证、动作成本与终止条件 |
| Q编码器 | [StateEncoder](../grounded_llm/core/qmap/model.py)及基础MLP | 原始状态特征、输入宽度与配置指定的结构 |
| 关系学习 | 固定距离读出、距离Huber及候选排序基础组件 | 精确标签、可达性、采样、留出及监督变体 |
| 地图槽位 | [state_q](../grounded_llm/core/reader/state_q.py)、[MapBatch](../grounded_llm/core/reader/memory.py) | 当前、完整目标、全部合法后继的对应关系 |
| LLM读取 | 共用投影与cross-attention | 任务文字、动作解析和停止答案 |

源、目标和后继分别编码。使用目标相对坐标的任务先把所有槽转换到同一查询坐标系，再共用状态编码器。布局、人员耗时等决定物理规则的上下文属于状态输入；目标通过独立目标槽位给出。环境提供后继，地图负责距离读取和动作选择。

各任务独立编排训练和评测，公共实现不导入任务或实验。参数及采用身份不在本页复制；编码器结构、距离几何、监督变体与数据范围不能笼统描述为所有任务完全一样。

统一距离数据使用同一查询约定：环境给出当前、完整目标、每个合法动作及其后继，地图按同一个目标坐标系返回当前、目标和后继向量，后继与动作地址一一对应。[统一查询入口](../grounded_llm/core/qmap/reader.py)调用读取器的 `query_vectors`，旧的绝对坐标读取器可直接提供 `encode`。对称任务读取 `max_i |Q(s)_i-Q(g)_i|`；有向任务按源到目标读取 `max(0,max_i(Q(s)_i-Q(g)_i))`。带权动作的即时成本由环境在地图执行评测时另加。精确距离、候选名次和最优动作随监督与验收记录保存，阶段一正式输入使用向量和动作地址。每批数据登记真实拓扑、权重指纹、读法和距离公式，旧混合距离数据单独保留。

这里的共同查询约定不表示两种距离公式相同。历史五任务最大距离 Encoder 的一批数据中，积木仍用有向最大差，其余四类使用对称 L∞；历史对称距离候选见[旧图验收](QMAP_INVENTORY.md)。地图到达率、地图对环境真值的排序质量、Encoder 对所给向量关系的读取质量分别验收。

## 训练、加载与复用入口

| 任务 | 正式训练编排 | 任务适配／加载 |
|---|---|---|
| 积木 | [full_graph_run.py](../experiments/blocks_distance_map/src/full_graph_run.py)，历史树关系入口保留 | [FrozenBoardMap](../grounded_llm/tasks/blocks/qmap.py) |
| 二阶魔方 | [独立训练](../experiments/cube2_qmap/src/run.py)、[循环修复](../experiments/cube2_qmap/src/cycle_repair.py) | [本任务QMap／MapReader](../grounded_llm/tasks/cube2/model.py) |
| 8-Puzzle | [独立训练](../experiments/puzzle8_qmap/src/run.py) | [本任务QMap／MapReader](../grounded_llm/tasks/puzzle8/model.py) |
| 寻路 | [纯Q训练](../experiments/path_qmap/src/run.py) | [reader.py](../grounded_llm/tasks/path/reader.py) |
| 推箱子 | [完整状态对训练](../experiments/new_tasks_qmap/src/relations.py) | [任务MapReader](../grounded_llm/tasks/sokoban/qmap.py)；未采用 |
| 移车出库 | 同一完整状态对训练入口，独立任务配置 | [任务MapReader](../grounded_llm/tasks/rush_hour/qmap.py)；限定选用 |
| 棋子交换 | 同一完整状态对训练入口，每棵树独立 | [任务MapReader](../grounded_llm/tasks/token_swapping/qmap.py) |
| 过桥 | 同一完整状态对训练入口，每个人数独立 | [任务MapReader](../grounded_llm/tasks/bridge/qmap.py) |
| 21／24点 | 同一完整状态对训练入口，按有限来源域与槽位配置 | [任务MapReader](../grounded_llm/tasks/game24/qmap.py) |
| 汉诺塔，九类外保留 | [独立训练](../experiments/hanoi_qmap/src/run.py) | [本任务QMap／MapReader](../grounded_llm/tasks/hanoi/model.py) |

公共批次采样和指标见[core/qmap](../grounded_llm/core/qmap)，SFT共用[core/sft](../grounded_llm/core/sft)。汉诺塔与魔方不合并成训练器；寻路使用`path_qmap`，不回退旧Q/V。旧路径只保留导入、缓存与历史复现兼容。

## Qmap要表达的关系

| 关系 | 数据构造 | 验证 |
|---|---|---|
| 自身与一步邻接 | 自身对、真实动作边与精确成本 | 零距离、一步成本误差 |
| 近中远层次 | 多源多目标、按精确距离分层 | 分桶误差、距离顺序 |
| 目标切换 | 同一起点配最优动作会变化的完整目标 | 首步是否按目标改变、两题能否完整完成 |
| 分支与连续执行 | 每个父状态的全部合法后继、替代最优分支、回退及绕路 | 完成、最优成本、首次错误、循环、死锁 |
| 可达与不可达 | 精确可达对、死锁、不同连通分量、同层异状态 | 可达召回及两类误判 |
| 范围扩展 | 新关系、新目标、新布局、新图新地图 | 分别记录各留出条件的验收结果 |

记预测剩余成本F(s,g)=D(Q(s),Q(g))。真实最短路满足

`d(s,g) = min_a [c(s,a) + d(T(s,a),g)]`。

正成本、可达且非目标的状态存在最优后继，使剩余成本下降。完整执行检查模型是否持续选择这类后继。

连通底图上的棋子排列互达；8-Puzzle按奇偶分量生成关系；推箱子和21／24点有方向性与不可恢复分支。21／24点每步元素数减1，可达时距离固定为元素数差，重点是保留解分支。过桥使用真实耗时，不以动作数替代成本。

## 数据与监督

物理图复用任务环境，单位成本标签由BFS得到，过桥用Dijkstra；教师表只用于准备、监督和裁判。选目标后计算源状态距离，同时保留全部物理候选。训练中的不可达真值保持无穷，配置指定有限代理标签；代理值不是精确无穷。

基础距离项拟合源—目标成本，排序项比较同目标下全部后继的“即时成本＋剩余成本”。单位成本任务即时成本相同；过桥须显式加入耗时。并列最优保留，不把回边或暂时远离目标位置的动作一律标错。仅最优动作目标、转移差值、辅助坐标等变体按配置和匹配比较单列。

数据按需要混合广域状态对、真实动作边、多目标完整候选、连续路径与训练失败分支。训练池、开发集、结构留出和独立验收各有职责；测试失败不用于同一验收条件的训练或重新选模。

覆盖分别统计场景、物理状态、动作边、源—目标关系、完整候选、目标和实际损失曝光。保护查询需包含其父状态及全部候选到目标的关系；若保护边界截断教师路径，应记录而非裁剪合法候选。目标到自身等末端关系的保护也可能切断监督链。

## 任务扩展与训练安排

八类范围及小OOD见[任务总览](README.md#任务能力总表)。各地图的采用范围和完成结果分别维护，地图组织如下。

- 寻路每张固定图、棋子交换每棵底图分别提供独立Qmap；新图地图本身通过与原LLM会读取分开验收。
- 推箱子当前按固定墙体对应地图，同墙体内改变箱子、玩家及完整目标；原跨墙共享条件仅保留为历史证据。
- 移车使用一张占格MLP覆盖训练车辆配置，限定采用已测熟悉布局范围；长程和新布局仍有失败。
- 过桥五人和六人分别训练，人数内覆盖配置耗时组合与完整人员／手电目标；范围外变化另验收。
- 21／24点限定1–10任取四数，四槽地图处理配置内后缀和中间目标；扩大来源域、独立初题或槽位上限另准备并验收。

正式地图验收分开报告完成率、最优成本、循环／死锁、可达误判和目标切换。采用权重与对应条件登记在selection中。

## 接入LLM的条件

Qmap、任务文字、正式SFT数据和LLM结果是不同阶段。联合训练按任务和小类组织，记录实际地图版本及曝光条件；新目标、同图新关系、新图新地图、未训练类别的比较分别定义。

每个读取样本提供当前、一个完整目标及全部合法后继，保持动作编号与环境一致；地图标签与精确教师距离不写入推理文字。达到目标和正确停止分别评价。八类池的Flan4／5／6类已完成终点读取评测；新地图下三组encoder已有完整结果，其余组仍待完整评测，分别见[Flan报告](../experiments/map_sft_baselines/results/report.md)与[编码器报告](../experiments/map_encoder_sft/archive/results/report.md)。

当前研究安排只维护在[项目状态页](../docs/PROJECT_STATUS_AND_TODO.md)。新任务结果与配置从[实验入口](../experiments/new_tasks_qmap/README.md)进入；历史设计同步页保留为[来源材料](https://zcnhpsd26tyi.feishu.cn/wiki/LStDwGVEQiageEkHL7Ncl95QnDi)，不替代当前采用记录。
