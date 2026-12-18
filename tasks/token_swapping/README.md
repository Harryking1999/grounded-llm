# Token Swapping（图上交换棋子）

图的每个顶点放一枚不同的棋子，通过相邻交换，把棋子移到指定位置。当前使用 **两棵10顶点树，各自对应独立Qmap**。

## 怎么玩

- 每个顶点始终恰好有一枚棋子。
- 每次选一条边，交换它两端的棋子，计一步。
- 不能跨越多条边直接交换，也不能同时执行多次交换。
- 每题给出完整起始排列和目标排列，所有顶点都匹配才算完成；交换次数越少越好。

在这棵连通树上，任意两个排列都能互相到达。难点是找到短解，所以同时评估完成率、最优率和多走了多少步。

## 在项目中怎么用

Qmap分别读取当前排列和目标排列，学习它们之间的最少交换次数。底图目前固定；换一棵树会改变合法动作和距离。

**旧图验收覆盖两棵十顶点树各自的目标相对 L∞ 地图。** 每棵树的三组固定题均全部最短完成，全图到达率均为 100%。权重见[采用记录](Qmap/selection.json)，与旧 L1 的比较见[棋子交换报告](../../experiments/new_tasks_qmap/results/token_swapping/report.md)。

## 来源与阅读入口

底图来自[tket公开测试实例](https://github.com/Quantinuum/tket/blob/4a554cbc2699de2f95da18eb3c30ff0961bcc536/libs/tktokenswap/test/src/Data/FixedCompleteSolutions.hpp)。这是软件测试题集，上游交换序列提供合法上界；本项目独立计算最优距离。

- [数据来源与固定树](data/README.md)
- [Qmap输入、目标与评测](Qmap/README.md)
- [正式任务文字](prompts/README.md)
