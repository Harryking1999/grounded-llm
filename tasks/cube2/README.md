# 二阶魔方任务工作区

主实验使用[冻结 V3](Qmap/selection.json)的目标相对地图。当前、目标和六个合法后继在同一目标坐标系中读取。[六任务旧图对照](../../experiments/map_encoder_sft/results/six_task_sft.md#六任务旧魔方图对照)换回固定复原图并替换相应示范。

历史 `goal_relative_inverse` 条件全状态完成 94.90%，Flan 同题复原 117/125、非复原目标 119/125。历史 Flan 4／5／6 类训练使用 `repair_guard` 和绝对状态编码。[原实验报告](../../experiments/cube2_qmap/results/report.md)

- [文字、规则与各组提示](prompts/README.md)：任务内原文；根目录 `TASK_TEXTS.md` 是自动集中副本。
- [数据准备与示例](data/README.md)：小例说明字段。
- [Qmap](Qmap/README.md)：训练、加载、选定权重与适用范围。
- [环境规则](../../experiments/cube2_qmap/src/environment.py)；[研究协议与实现](../../experiments/cube2_qmap/README.md)。
- 当前进展与下一步只维护在 [项目状态页](../../docs/PROJECT_STATUS_AND_TODO.md)。

按本任务独立准备数据、训练和评测。共用 MLP、距离与排序损失等基础组件；不同任务的状态编码、动作、采样与训练入口分别维护。
