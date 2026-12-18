# 二阶魔方 Qmap

主实验 V3 按目标相对坐标读取。版本见[本任务登记](selection.json)的 `main_experiments` 与[冻结清单](../../../experiments/map_encoder_sft/configs/stage0_release_v3.json)。

## 分任务建图与历史验收

旧批次统一 L∞ 的完成率、相对目标解释和候选位置见[魔方报告](../../../experiments/cube2_qmap/results/report.md)。[selection.json](selection.json)记录旧采用及目标相对逆对称版本，不因新候选出现自动覆盖。

`MapReader(..., coordinate_frame="goal_relative")` 把任意目标转换为复原问题。模型沿用 `inverse_symmetry=true`，保持原 128 维输出和 L∞。原默认绝对状态读法与相对目标读法属于不同条件，报告时应明确。

训练入口分别为 `experiments/cube2_qmap/src/run.py`、`cycle_repair.py` 和 `fixed_goal.py`。原语言模型实验继续使用各自冻结的权重和读法；新候选不会自动替换旧数据。
