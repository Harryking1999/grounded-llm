# 任务、地图与结果入口

按任务查规则、数据、原文提示和地图。主实验的权重范围由各任务 `Qmap/selection.json` 的 **`main_experiments`** 登记，指向同一份[Stage 0 V3 清单](../experiments/map_encoder_sft/configs/stage0_release_v3.json)。历史采用、研究候选和旧图验收保留在各自的条件下。

## 任务能力总表

2026 年 12 月 6 日冻结八类任务的 11 张物理地图，均用 L∞。主实验一为 6+2，主实验二为 4+4。“留出”约束相应模型的训练和选点，每个任务仍有独立的地图。参考任务如何参与练习生成见[数据边界](../docs/experiment_guide/02-transfer.md#blind)。

| 任务 | 主实验一 | 主实验二 | V3 图数 | 读取和判定时要核对 |
|---|---|---|---:|---|
| 积木 | 训练 | 参考 | 1 | 原八种形状、12 次构造。清空与指定完整目标按 `goal_xor` 变换，保留全部合法后继 |
| 二阶魔方 | 训练 | 参考 | 1 | 六个原动作，`goal_relative` 把目标转为复原。旧魔方图补充对照单列 |
| 寻路 | 训练 | 参考 | 2 | 256 节点，按拓扑匹配权重，纯 Q 读取。旧图验收覆盖的四张图另查 |
| 过桥 | 训练 | 参考 | 2 | 五人和六人分别建图。评动作总代价须加当步耗时。V3 六任务训练包含六人 |
| 八数码 | 训练 | 留出 | 1 | 3×3 可解分量。`goal_normalized` 用对称与数字重命名将目标空格归为角、边或中央 |
| 棋子交换 | 训练 | 留出 | 2 | 两棵十顶点树各九个动作，目标相对编号。主实验一训练原树，另一棵为小 OOD |
| 移车 | 留出 | 留出 | 1 | 无墙 6×6，目标指定全部车辆位置。熟悉布局的留出题与陌生布局分开 |
| 21／24 点 | 留出 | 留出 | 1 | 有限数字域，精确有理数多重集，一步合并两数 |

推箱子固定墙体尚无采用图，[汉诺塔](hanoi/README.md)保留八盘历史条件，均未纳入 V3。物理图数、同图保存的权重数和测试任务数各有含义。地图贪心由环境判到达，语言模型另考核主动停止。[V3 逐任务贪心与换图](../experiments/map_encoder_sft/results/exercise_random.md#固定-v3-八任务终测)

## 任务、数据与地图入口

下表的分任务报告记录各自建图实验及[旧图验收](QMAP_INVENTORY.md)。复现某次执行还需核对当批 `registry.json`、坐标系、数据清单与题号。发布包与各任务 `Qmap/checkpoints/` 中的本地权重均留在 Git 外。

| 大类 | 任务与规则 | 数据说明 | 地图与采用记录 | 结果 |
|---|---|---|---|---|
| 积木 | [任务](blocks/README.md)／[文字](blocks/prompts/README.md) | [data](blocks/data/README.md) | [Qmap](blocks/Qmap/README.md)／[selection](blocks/Qmap/selection.json) | [报告](../experiments/blocks_distance_map/results/blocks12_joint_report.md) |
| 二阶魔方 | [任务](cube2/README.md)／[文字](cube2/prompts/README.md) | [data](cube2/data/README.md) | [Qmap](cube2/Qmap/README.md)／[selection](cube2/Qmap/selection.json) | [实验结果](../experiments/cube2_qmap/README.md) |
| 8-Puzzle | [任务](puzzle8/README.md)／[文字](puzzle8/prompts/README.md) | [data](puzzle8/data/README.md) | [Qmap](puzzle8/Qmap/README.md)／[selection](puzzle8/Qmap/selection.json) | [报告](../experiments/puzzle8_qmap/results/report.md) |
| 寻路 | [任务](path/README.md)／[文字](path/prompts/README.md) | [data](path/data/README.md) | [Qmap](path/Qmap/README.md)／[selection](path/Qmap/selection.json) | [报告](../experiments/path_qmap/results/report.md) |
| 推箱子 | [任务](sokoban/README.md)／[文字](sokoban/prompts/README.md) | [data](sokoban/data/README.md) | [Qmap](sokoban/Qmap/README.md)／[selection](sokoban/Qmap/selection.json) | [报告](../experiments/new_tasks_qmap/results/sokoban/report.md) |
| 移车出库 | [任务](rush_hour/README.md)／[文字](rush_hour/prompts/README.md) | [data](rush_hour/data/README.md) | [Qmap](rush_hour/Qmap/README.md)／[selection](rush_hour/Qmap/selection.json) | [报告](../experiments/new_tasks_qmap/results/rush_hour/report.md) |
| 棋子交换 | [任务](token_swapping/README.md)／[文字](token_swapping/prompts/README.md) | [data](token_swapping/data/README.md) | [Qmap](token_swapping/Qmap/README.md)／[selection](token_swapping/Qmap/selection.json) | [报告](../experiments/new_tasks_qmap/results/token_swapping/report.md) |
| 过桥 | [任务](bridge/README.md)／[文字](bridge/prompts/README.md) | [data](bridge/data/README.md) | [Qmap](bridge/Qmap/README.md)／[selection](bridge/Qmap/selection.json) | [报告](../experiments/new_tasks_qmap/results/bridge/report.md) |
| 21／24点 | [任务](game24/README.md)／[文字](game24/prompts/README.md) | [data](game24/data/README.md) | [Qmap](game24/Qmap/README.md)／[selection](game24/Qmap/selection.json) | [报告](../experiments/new_tasks_qmap/results/game24/report.md) |

## 语言模型与历史比较

- [六任务直连地图及纯文本成绩](../experiments/map_encoder_sft/results/six_task_sft.md)给出主实验一开发曲线和独立终测。
- [三阶段实验](../experiments/map_encoder_sft/results/three_stage_report.md)给出迁移结果。[历史读出](../experiments/map_encoder_sft/results/three_stage_evidence.md#早期对照从距离排序到环境执行)保留早期 A–E 与前 32 项诊断。
- [原编码器实验](../experiments/map_encoder_sft/archive/results/report.md)、[原 Flan 比较](../experiments/map_sft_baselines/results/report.md)使用各自冻结的地图与题集，不能用新 Qmap 成绩替换。
- 汉诺塔另见[任务](hanoi/README.md)、[采用记录](hanoi/Qmap/selection.json)。
- 旧任务能力表、逐次优化和未纳入当前范围的小类安排保存在[仓库外归档](../DEVELOPMENT_MACHINES.md#9-2026-11-12-工作区归档)。

公共实现见[Qmap 方法](QMAP_METHOD.md)，当前优先级见[项目状态](../docs/PROJECT_STATUS_AND_TODO.md)。提示原文在各任务 `prompts/README.md`，根目录 `TASK_TEXTS.md` 为生成副本。
