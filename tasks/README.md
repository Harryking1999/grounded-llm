# 任务、地图与结果入口

本页维护任务范围和文件入口。**旧图统一距离的成绩只在[Qmap 验收汇总](QMAP_INVENTORY.md)汇总**；各任务报告给出比较与证据。`Qmap/selection.json` 记录已经采用的旧版本，新候选在未明确采用前不覆盖它。

## 任务能力总表

| 任务 | 物理规则与地图范围 | 当前读取条件 |
|---|---|---|
| 积木 | 原八种形状、12 次构造；清空及指定完整目标。形状数与积木块数不同 | 非空目标异或后复用清空地图；有向最大距离 |
| 二阶魔方 | 六个原动作，同一完整魔方状态图 | 相对目标转换为复原，原逆对称与 L∞ |
| 八数码 | 3×3，一个已核验可解分量 | 棋盘对称与编号变换，将目标归为角、边、中央；L∞ |
| 寻路 | 当前保留四张不同的 256 节点图 | 每图独立权重；L∞，纯 Q 选择 |
| 过桥 | 五人、六人分别一套地图；各自覆盖配置内耗时组合 | L∞；动作分数加即时耗时 |
| 移车 | 无墙 6×6，所有车辆位置构成完整目标 | 当前只要求熟悉车辆布局；L∞ |
| 棋子交换 | 两棵独立的十顶点树，各自九个交换动作 | 原 L1 是默认地图；两棵树的目标相对 L∞ 均已按验证集选点，各自登记为独立条件 |
| 21／24 点 | 原有限数字域，精确有理数多重集；一步合并两数 | 默认采用原有向地图；对称 L∞ 候选通过基本验收，两步中间目标低于 90% |
| 推箱子 | 固定墙体、箱子和玩家的完整目标 | 连续执行未通过，暂无采用地图 |
| 汉诺塔 | 原八盘条件 | 历史地图保留，不属于本轮统一距离优化 |

同一物理图的多个 checkpoint 是训练版本，不另算地图。Qmap 到达率是模型按距离连续选择合法后继的成绩；LLM 读取地图后是否会排序、选择动作或停止，需看对应语言模型实验。

## 任务、数据与地图入口


默认采用权重、正式配置及适用范围维护在各任务的 `selection.json`。对应本地权重位于 `Qmap/checkpoints/`，不提交 Git。研究候选保留在各实验输出目录，其结果与默认采用分开记录。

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
- [三阶段实验](../experiments/map_encoder_sft/results/three_stage_report.md)集中给出 Encoder、A–E 与前 32 项结果。
- [原编码器实验](../experiments/map_encoder_sft/archive/results/report.md)、[原 Flan 比较](../experiments/map_sft_baselines/results/report.md)使用各自冻结的地图与题集，不能用新 Qmap 成绩替换。
- 汉诺塔另见[任务](hanoi/README.md)、[采用记录](hanoi/Qmap/selection.json)。
- 旧任务能力表、逐次优化和未纳入当前范围的小类安排保存在[仓库外归档](../DEVELOPMENT_MACHINES.md#9-2026-11-12-工作区归档)。

公共实现见[Qmap 方法](QMAP_METHOD.md)，当前优先级见[项目状态](../docs/PROJECT_STATUS_AND_TODO.md)。提示原文在各任务 `prompts/README.md`，根目录 `TASK_TEXTS.md` 为生成副本。
