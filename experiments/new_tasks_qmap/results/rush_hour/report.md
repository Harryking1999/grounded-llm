# 移车 Qmap

**按当前限定的熟悉车辆布局验收，统一 L∞ 两组均达到 100%。** 陌生布局不是当前继续优化范围。

规则为无墙 6×6，一辆车沿自身方向滑动任意合法距离计一步；目标是全部车辆的完整位置。

| 固定验收组 | 到达 | 平均距离误差 | 候选两两比较正确率 |
|---|---:|---:|---:|
| 熟悉布局，留出状态关系 | 1024/1024 | 0.50 步 | 95.2% |
| 熟悉布局，留出目标 | 1024/1024 | 0.70 步 | 91.4% |

统一候选为 `qmap_followup_20261110/rush_authorized_long_paths_continue/acceptance_step_008000.pt`，位于 029 持久运行根 `/storage/zhangyueLab/wengyixuan/fzz/runs/`。旧 L1 采用保留，见[采用记录](../../../../tasks/rush_hour/Qmap/selection.json)。新候选尚未覆盖该采用文件。

旧跨布局实验中，随机中间起点与困难原始起点的成功率均明显低于熟悉布局；增加长路径数据未解决这一差距。按用户收窄后的范围，本页不再把跨布局问题列为当前达标障碍，也不将熟悉布局的 100% 推广到陌生布局。

[重拟合配置](../../configs/rush_hour/rush_hour_linf_scale2000_refit.json)保留原输入与完整候选监督。详细固定题计数见持久运行根 `four_encoder_four_linf_20261111/qmap_quality_audit_initial.json`。历史跨布局分析和原报告已归档，位置见[机器手册](../../../../DEVELOPMENT_MACHINES.md#9-2026-11-12-工作区归档)。
