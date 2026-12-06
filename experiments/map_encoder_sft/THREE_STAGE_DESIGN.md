# 双向量接口的三阶段设计

每个任务提供冻结的 Qmap。共享接口读入当前、目标和每个合法后继，保留候选和动作编号的对应关系。环境逐步执行动作并提供下一状态。[逐层示例与结构图](results/two_vector_architecture.md)

| 阶段 | 更新参数 | 输出与检验 |
|---|---|---|
| 编码地图关系 | 共享 Encoder、A/B 分支和读出头 | A 判断到达并推荐最近动作，B 编码合法编号和距离顺序。用头部预测检验地图关系。 |
| 对齐语言 | A/B 到语言模型的投影 | 在两个地图标记位置写入向量，固定 Encoder 和底座，用 LLM 实际生成的编号、判断和排序检验对齐。 |
| 执行动作 | 语言模型 LoRA | 固定前两阶段，按完整轨迹学习行动与报停。固定全部参数后替换任务 Qmap，在环境里复核到达、正确停止和成本。 |

历史 Exercise 的合成图参考过真实地图，阶段验收和选点也用过真实题。严格迁移所需的划分和选点方案待确认。[训练范围与逐任务成绩](results/three_stage_report.md) · [迁移协议草案](../../docs/experiment_guide/02-transfer.md)

五任务配对／共同 Encoder 及旧 CrossAtt 读出方案保存在[11 月设计归档](archive/five_task_reader_design.md)。[最初的三阶段方案](archive/THREE_STAGE_INITIAL.md)保留当时的监督与提示。
