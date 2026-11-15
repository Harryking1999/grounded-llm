# 寻路任务工作区

使用 `experiments/path_qmap` 的纯 Q 入口。旧采用权重由 selection 记录；当前统一 L∞ 的四张物理图、身份和结果见[寻路报告](../../experiments/path_qmap/results/report.md)。

- [文字、规则与各组提示](prompts/README.md)：任务内原文；根目录 `TASK_TEXTS.md` 是自动集中副本。
- [数据准备与示例](data/README.md)：小例说明字段。
- [Qmap](Qmap/README.md)：训练、加载、选定权重与适用范围。
- [环境规则](../../experiments/external_map_interface/src/transitions.py)；[研究协议与实现](../../experiments/path_qmap/README.md)。
- 当前进展与下一步只维护在 [项目状态页](../../docs/PROJECT_STATUS_AND_TODO.md)。

按本任务独立准备数据、训练和评测。共用 MLP、距离与排序损失等基础组件；不同任务的状态编码、动作、采样与训练入口分别维护。

已有历史强模型材料：[Qwen3-32B 五图 120 题](../../experiments/external_map_interface/archive/docs/results/path256_qwen32b_thinking.md)。它使用旧整段路径协议，与新 Q 的固定图关系留出评测不是同题匹配比较，不直接相减。
