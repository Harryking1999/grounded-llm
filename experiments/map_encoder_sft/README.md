# 地图编码器与 LLM 读取

固定5类版的50,000条轨迹预算，用当前采用的Qmap重新生成并认证完整轨迹、向量与排序，比较地图特征提取、cross-attention读取方式和主干训练范围。实验定义见[DESIGN](DESIGN.md)，正式参数与首批顺序见[配置](configs/five_task_50k.json)。

三组已完成全参模型的最佳ID、终点OOD、跟图率、NDCG、最优解率与随机对照见[结果报告](results/report.md)，逐任务与小类指标见[数据表](results/scores.csv)。

后续方案的研究问题、信息流、分阶段控制与架构图见[地图特征的语义对齐与利用](THREE_STAGE_DESIGN.md)。

## 路径与实现

| 路径 | 职责 |
|---|---|
| `configs/five_task_50k.json` | 原4层8组及地址K当前原点4组、数据与训练预算、GPU分配和训练依赖；2层只登记为备用 |
| `src/prepare.py` | 优先保留原起终点，用新地图生成认证路线、统一目标坐标、匹配难度并统计覆盖变化 |
| [core/reader/contextual.py](../../grounded_llm/core/reader/contextual.py) | 共同／配对特征编码；保持当前、目标与全部候选输出 |
| [core/reader/build.py](../../grounded_llm/core/reader/build.py) | 根据配置构造encoder与既有cross-attention |
| [core/reader/fusion.py](../../grounded_llm/core/reader/fusion.py) | 每层独立Q/K/V投影、门控残差、快照可见性和共享编码结果 |
| [core/sft/modeling.py](../../grounded_llm/core/sft/modeling.py) | 合并各组配置，设置全参／冻结范围，加载训练与推理权重 |
| [任务适配](../../grounded_llm/tasks/state_graph_sft.py) | 当前、目标和全部候选的目标坐标转换与在线评测 |
| [原SFT入口](../map_sft_baselines/src/train.py) | 复用数据重编号、公共训练、恢复与保存 |
| [原队列](../map_sft_baselines/src/queue.py)、[bridge](../map_sft_baselines/src/bridge.py) | 两卡训练lane、028／4090共享分片评测与原早停规则 |
| `tests/test_contextual_reader.py` | 候选对应、padding、配对隔离、时间线、冻结梯度与checkpoint读取 |
| [results/data_preparation.json](results/data_preparation.json) | 新50k验收：原查询保留数、补题数、难度匹配与起终点／路径覆盖变化 |

所有baseline分别从同一基座开始，共用一份按新地图重建的50k数据。原5类来源为028的 `data/flan_generalization_6f2af92/categories5`；原数据与旧结果保持原条件。

当前原点条件见[设计](DESIGN.md#以当前状态为参照)：共同／配对各做全参与冻结，输入为零向量current与相对current的目标、候选Q，地址K不变。两个冻结组每组单卡、micro-batch 1、梯度累计4次，优先启动；两个全参组每组两卡、micro-batch 1、梯度累计2次，在训练卡成对释放后接续，均为有效batch 4，不等待原组全部结束。仍使用同一run下各自独立的baseline目录。训练与评测部署的源码版本、进程和接续状态维护在该run的 `current_relative_runtime.json`；原八组源码身份保留。

原八组训练起始源码为 `80357b7`，对应路径如下；连接与Python入口见[机器手册](../../DEVELOPMENT_MACHINES.md)。

| 内容 | 028路径 |
|---|---|
| 已提交源码 | `/ssdwork/zhanghanyue/grounded_llm/code/map_encoder_80357b7/` |
| 各组共享的新50k数据 | `/ssdwork/zhanghanyue/grounded_llm/data/map_encoder_80357b7/` |
| 训练与评测输出 | `/ssdwork/zhanghanyue/grounded_llm/runs/map_encoder_80357b7/` |

4090在 `/home/gongruochen/grounded_llm/` 下使用同名的 `code/`、`data/`、`runs/` 子目录，仅保存评测所需数据、受限推理缓存和答卷。PID、实时GPU、日志与进度在上述忽略的run及本地 `runs/remote_status/` 中维护。

## 运行入口

```bash
python -m experiments.map_encoder_sft.src.prepare --config experiments/map_encoder_sft/configs/five_task_50k.json --source ORIGINAL_FIVE_TASK_DATA --sources ORIGINAL_SOURCE_PATHS --out NEW_DATA --model-path MODEL --workers 8
python -m experiments.map_sft_baselines.src.queue train --config experiments/map_encoder_sft/configs/five_task_50k.json --data NEW_DATA --model-path MODEL --root RUN
python -m experiments.map_sft_baselines.src.queue evaluate --config CONFIG --data NEW_DATA --model-path MODEL --root RUN --q-checkpoint NEW_DATA/blocks/qmap.pt --gpus 6
```

跨机评测使用原bridge与共同分片authority，避免重复领取；实际路径映射、认证和缓存限额由忽略的runtime profile提供。两层备用不会自动加入训练队列。

028采用六卡训练、两卡评测：全参组使用0—1号卡；四个冻结LLM组分别使用2、3、4、5号卡；6—7号卡评测。全参为2卡×micro-batch 1×累计2次，冻结组为1卡×micro-batch 1×累计4次，有效batch均为4。4090继续使用1—4号卡评测。

冻结组由双卡续接单卡时，使用完整恢复断点，保留训练步数、AdamW状态、学习率调度与数据位置，恢复原rank 0随机状态。候选重编号按seed、epoch与样本index确定；每次全局更新的四条轨迹保持一致。浮点归约与随机运算按单卡拓扑继续。`--allow-topology-change`仅允许冻结DDP由2卡改为1卡、有效batch与其余训练条件相同的续训。

## 地址K终点：ID关地图对照

原四个地址K组（共同／配对 × 全参／冻结）在250,000步终点增加 `RO_MAP_OFF`，使用原常规ID的1,250题，每任务250题。正常RO与关图均使用同一权重、题目、候选顺序、完整文字提示、排序要求、32步动作预算和确定性解码；原正常RO已有答卷直接复用，未收齐的继续补齐。当前相对编码四组不在此项范围内。

关图在加载权重后把所有cross-attention门控置零，移除地图残差；不改encoder输入、不清空文字、不换伪地图。该操作与之前小样本的全部V置零等价。正常条件和关图条件分别自主执行，后续状态和模型历史可以因动作不同而分叉。因此整题差值衡量移除地图注入的总效应，不能把不同状态上的逐步差值解释为同状态因果效应。

按任务比较到达、正确停止、最优完成、跟图率、排序NDCG、控制格式和首步物理动作变化。关图仍保留排序输出要求，得分参照仍是原冻结地图；跟图率表示选择与地图一致，不表示实际使用地图。关闭地图后仍成功，说明该条件下其他输入或已学参数足以支持解题，尚不能区分文字推理、固定任务记忆和其他线索。关闭后下降则支持依赖地图注入，但也可能包含移除训练条件造成的分布变化。

使用原分片队列，仅四组250k节点增加该模式，优先占用028的6、7号评测卡，4090继续正常RO。当前批次完成后恢复028原队列；仍在训练的配对地址冻结组到达终点后自动再次优先执行。本地推理权重直接链接028完整终点，不占用4090缓存。输出位于原run下的 `id_map_off/evaluation/<baseline>/checkpoint-250000/RO_MAP_OFF_*/`，不覆盖正常答卷。编排入口为 `src/map_off_evaluation.py`，预算及范围见 `configs/id_map_off.json`。

## 终点 OOD 评测

[终点评测入口](src/final_evaluation.py)读取每组 `finished.json` 指定的终点权重，复用原 `queue evaluate`，按[终点评测配置](configs/final_evaluation.json)运行已冻结的2,000题：五类各125题ID、各125题类内OOD，另三类各250题整类OOD。仅评自主执行RO；已有TF答卷保留为历史结果，不再调度TF。检查点选择不使用OOD结果。

输出为两机各自的 `runs/map_encoder_80357b7/final_evaluation/`。4090的 `evaluation/` 统一领取分片并保留完整逐题结果，`results/` 在完成RO后汇总并回传028；028的 `controller.json` 记录交接状态。4090优先复用原缓存权重，通过硬链接供终点评测使用；必要时回收已有源权重的闲置ID推理缓存，总预算沿用[缓存配置](configs/evaluation_cache.json)。

优先级为**终点评测 > 每50,000步整数节点 > 其他检查点**。有待评终点时，控制器让两机已有分片完成并发布，把028的6—7号卡与4090的1—4号卡都交给终点评测；ID权重桥接暂停。完成当前待评终点的RO后，两机恢复ID及桥接。后续组训练结束时自动执行相同交接；训练队列独立运行。

```bash
python -m experiments.map_encoder_sft.src.final_evaluation --root RUN --data NEW_DATA --model-path MODEL --policy experiments/map_encoder_sft/configs/final_evaluation.json
```

该入口在028后台运行，沿用runtime中的跨机认证，凭据仅从stdin进入进程。
