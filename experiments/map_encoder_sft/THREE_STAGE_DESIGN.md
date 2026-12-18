# 双向量接口的三阶段设计

每个任务提供冻结的 Qmap。共享接口读入当前、目标和每个合法后继，保留候选和动作编号的对应关系。环境逐步执行动作并提供下一状态。[逐层示例与结构图](results/two_vector_architecture.md)

| 阶段 | 更新参数 | 输出与检验 |
|---|---|---|
| 编码地图关系 | 共享 Encoder、A/B 分支和读出头 | A 判断到达并推荐最近动作，B 编码合法编号和距离顺序。用头部预测检验地图关系。 |
| 对齐语言 | A/B 到语言模型的投影 | 在两个地图标记位置写入向量，固定 Encoder 和底座，用 LLM 实际生成的编号、判断和排序检验对齐。 |
| 执行动作 | 语言模型 LoRA | 固定前两阶段，按完整轨迹学习行动与报停。固定全部参数后替换任务 Qmap，在环境里复核到达、正确停止和成本。 |

**主实验二采用 4+4。** 四参考 Exercise2 用参考任务的几何与积木局部向量合成练习，Exercise-Random 独立生成。每条路线内部共享阶段一，两种底座分别训练投影和执行 LoRA。阶段三按各自 1,250 道合成开发题选点，固定全部权重后在 1,375 道真实题上检验迁移。旧版 Exercise 的真实验收与选点仅属于历史比较。[信息范围](../../docs/experiment_guide/02-transfer.md#blind) · [阶段结果](results/three_stage_report.md)

五任务配对／共同 Encoder 及旧 CrossAtt 读出方案保存在[11 月设计归档](archive/five_task_reader_design.md)。[最初的三阶段方案](archive/THREE_STAGE_INITIAL.md)保留当时的监督与提示。
