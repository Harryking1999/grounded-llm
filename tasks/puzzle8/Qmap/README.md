# 八数码 Qmap

主实验 V3 使用目标归一化坐标。版本见[本任务登记](selection.json)的 `main_experiments` 与[冻结清单](../../../experiments/map_encoder_sft/configs/stage0_release_v3.json)。

## 分任务建图与历史验收

统一 L∞ 的角、边、中央目标成绩和两个保留候选见[八数码报告](../../../experiments/puzzle8_qmap/results/report.md)。[selection.json](selection.json)继续记录原 L1 复原及目标规范化版本。

`MapReader(..., coordinate_frame="goal_normalized")` 对当前、目标和全部合法后继使用相同棋盘对称与数字重命名，将目标空格归为角、边、中央。物理动作仍在原棋盘执行。默认绝对编号读法不能与该读法的成绩混报。

训练入口为 `experiments/puzzle8_qmap/src/run.py`。旧复原权重和 `goal_normalized_290000.pt` 保留；完整数据、原采用范围与配置见 selection 和[数据说明](../data/README.md)。
