# 积木 Qmap

主实验 V3 清空与完整目标共用异或坐标系。版本见[本任务登记](selection.json)的 `main_experiments` 与[冻结清单](../../../experiments/map_encoder_sft/configs/stage0_release_v3.json)。

## 分任务建图与历史验收

旧批次统一距离候选及三类成绩见[积木报告](../../../experiments/blocks_distance_map/results/blocks12_joint_report.md)。[selection.json](selection.json)继续记录旧采用权重，旧 889/1000 成绩属于该基线，不代表最新统一版。

非空目标以 `FrozenBoardMap.load(checkpoint, coordinate_frame="goal_xor")` 读取。当前、目标和全部合法后继一起做异或；目标为空时就是原清空输入。动作编号与真实后继保留，不过滤破坏目标的合法动作。

原训练入口为 `experiments.blocks_distance_map.src.full_graph_run`，固定清空验收为 `blocks12_eval`。数据见[固定清空题](../data/clear1000.json)，原采用及加载范围以 selection 为准。模型、优化器、采样和随机状态需一起保留以完整恢复。
