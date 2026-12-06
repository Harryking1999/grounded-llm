# 积木：任务文字与监督格式

状态：当前主条件采用八形状、10×10 棋盘，按 12 次放置构造；“八形状”是动作目录，主评测配置见 [sol_high_40.json](../../../experiments/task_text_baselines/configs/sol_high_40.json)。15×15、20 块、含 S/Z 的加难条件已停止，仅保留为补充探索，不改变此处规则。

## 共享任务描述与规则

以下文字沿用当前 `blocks_prompt.initial_prompt`；初始／目标棋盘由实例填入。

```text
Find a valid sequence of removals from the initial board to the goal board, as short as you can.
Reaching the goal is the first priority; among valid solutions, prefer fewer moves.

Rules: The board is a 10x10 binary grid. 1 means occupied and 0 means empty.
An action remove(shape_id,row,col) removes one listed shape at its zero-based top-left anchor.
Every occupied shape cell must overlap a currently occupied board cell and lie inside the board.
Only those cells are removed. Empty shape cells impose no constraint.
Use only the listed orientations. Shapes may be reused; there is no gravity or inventory limit.
Reach the goal board exactly, including any occupied cells that must remain.
Shapes (/ separates rows): 0=11/10; 1=10/11; 2=11/01; 3=01/11; 4=1/1; 5=11; 6=1/1/1; 7=111

Initial board:
{initial_board_10_rows}

Goal board:
{goal_board_10_rows}
```

## 地图组／CoT 组：每轮环境更新

```text
[Environment update]
Current board:
{current_board_10_rows}
Actual executed actions: {executed_actions_or_none}
Legal next moves:
{local_id}: remove({shape_id},{row},{col})
...
Candidate numbers may change between turns; use only the numbers above.
[/Environment update]
```

使用真实执行结果更新，本轮 ID 不是全局动作编号。地图组另收当前／目标／全部合法后继的冻结 Q 槽位；无地图组不收 Q。

## 输出格式与 CoT 监督答案

当前地图组使用 ranking-first：先输出地图距离排序，再输出简短 Reason，最后输出一个控制标签。

```text
Map-distance ranking to the goal, closest to farthest: {nearest_10_candidates_plus_current_with_<and_=}.
Reason: Clearing {cells} is legal, preserves all goal cells, and leaves a solvable board with one fewer removal needed.
<action>{local_candidate_id}</action>
```

若本次动作直接到达目标，Reason 为 `Reason: Clearing {cells} is legal and leaves exactly the goal board.`；已在目标时为：

```text
Reason: The current board exactly matches the goal; no further removal is needed.
<done/>
```

当前无地图 7B 监督为相同事实依据与动作，即 R→A，不输出排序。它使用简短 Reason，后续长 CoT 文本、是否改为排序＋A，均待讨论，未替换已有运行。排序是 Q 距离顺序，动作正确性由环境裁判另判。

完整实际首轮格式指令与后续更新见同目录 `example.md`，由 `python -m tasks.blocks.data.prepare_example` 调用当前运行的提示函数生成。权威实现：`experiments/flamingo_map_reader/src/blocks_prompt.py`、`experiments/map_sft_baselines/src/common.py`、`experiments/llm_task_sft/src/protocol.py`。

## SOTA 组／32B 组

采用上面的共享任务描述与规则，一次输出剩余动作，无中途环境反馈：

```text
Plan the complete remaining sequence from the current board and output it once. There is no intermediate feedback; the judge stops at the first illegal action.
Return JSON with "actions" (an array of objects with integer shape_id, row, col) and "final_status" ("solved", "no_solution", or "unsolved").
Use "solved" when your sequence reaches the goal; if already at the goal, output an empty actions array. Use "no_solution" only when the goal is unreachable, not merely because you could not find a plan; otherwise use "unsolved".
```

动作使用物理参数而非本轮候选 ID；不要求 `board_after`。已在目标时使用 `{"actions":[],"final_status":"solved"}`。输出预算以对应实验正式配置为准。与地图／CoT 逐轮条件的反馈方式不同，报告时注明。旧 SOTA／32B 整段计划条件还使用过不同形状目录与空目标。

## 地图关系问答：回答格式

第二阶段的 system 消息仅指定回答格式。

```text
Answer only Yes or No.
```

## 地图关系问答：到达

user 消息只问状态是否相同。前三行用于训练，第四行留出。

```text
Is current the same state as goal?
Does current match the goal state?
Do current and goal represent the same state?
Are the current state and the goal state identical?
```

## 地图关系问答：远近

`{left}`、`{right}` 填入 current 或 candidate 编号。前三行训练，第四行留出。

```text
Is {left} closer to goal than {right}?
Does {left} have a shorter remaining distance to goal than {right}?
Is {right} farther from goal than {left}?
Is the distance to goal smaller for {left} than for {right}?
```

## 第二阶段序列排序：规则

完整排序使用下述共用要求；运行时加入一行 `Example: ...` 示范。

```text
Rank current together with every legal candidate by remaining map distance to goal, from closest to farthest.
Return only current and candidate IDs separated by spaces, with no explanation.
Use current exactly once and every given candidate ID exactly once. Do not include goal as a separate item.
```

## 第二阶段序列排序：问法

前八行训练，第九、十行开发，最后两行最终测试。每步输出 current 和全部一步合法候选。

```text
Order current and all legal candidates by remaining map distance to goal, closest first.
What is the complete nearest-to-farthest ordering of current and candidates 1 through {N}?
Start with the item nearest to goal and continue until current and every legal candidate have been listed.
Write a sequence of current and all legal candidates in which each item is no farther from goal than the next.
Place current at its distance-correct position among all legal candidates and return the complete closest-first sequence.
Compare current with all of its immediate legal successors, and list every item from nearer to farther from goal.
Arrange current and candidates 1 through {N} so that remaining map distance to goal never decreases from left to right.
Return a permutation of current and candidates 1 through {N}, sorted by remaining map distance to goal from smallest to largest.
Give the full distance ordering of current and the {N} legal candidates, with items farther from goal appearing later.
How should current and all candidate IDs be arranged when the closest item must come first and the farthest last?
Using the map, produce the complete ordering of current and all {N} candidates such that nearer-to-goal items precede farther-to-goal items.
Which sequence contains current and each legal candidate once, going from the smallest remaining map distance to the largest?
```

## 第二阶段序列排序：前缀规则

```text
Compare current and every legal candidate by remaining map distance to goal. Output only the requested closest items, from closest to farthest.
Return only current or candidate IDs separated by spaces, with no explanation or repeated items.
Include current only if it belongs in the requested prefix. Do not include goal as a separate item.
```

## 第二阶段序列排序：最近候选输入

```text
This state has {N} legal candidates. The map provides current, goal, and only these {M} candidate IDs: {IDS}.
Compare current and the provided candidates by their distance to goal. Return the {K} closest items in order, using their original IDs or current. Do not output unavailable IDs or repeat an item.
```

## 第二阶段序列排序：最近候选规则

```text
Compare current and every provided candidate by remaining map distance to goal. Output only the requested closest items, from closest to farthest.
Return only current or provided candidate IDs separated by spaces, with no explanation or repeated items.
Include current only if it belongs in the requested prefix. Do not include goal as a separate item.
```

## 第二阶段序列排序：前缀问法

前八行训练，第九、十行开发，最后两行最终测试。

```text
Order current and all legal candidates by remaining map distance to goal and return the first {K}.
What are the {K} nearest items among current and candidates 1 through {N}, in order?
Start with the item nearest to goal and stop after listing {K} items.
Write the closest-first sequence of {K} items from current and the legal candidates.
Place current at its distance-correct position among all legal candidates and return the closest {K} items.
Compare current with all of its immediate legal successors and list the {K} nearest items in order.
From current and candidates 1 through {N}, return the nearest {K} items with distance nondecreasing.
Return the first {K} items of the nearest-to-farthest ordering of current and candidates 1 through {N}.
Give the first {K} items of the distance ordering of current and the {N} legal candidates.
Which {K} items are closest to goal among current and all candidate IDs, from closest to farthest?
Using the map, return the closest {K} items from current and all {N} candidates, in distance order.
List the {K} nearest items once each, from the smallest remaining map distance to the largest.
```

## 两阶段直接执行：few-shot 格式示例

三个固定格式示例用于未训练第三阶段的直接执行评测，覆盖动作、并列排序和停止。示例中的顺序与动作仅描述示例；当前测试题的距离、名次和最佳候选不进入输入。

```text
[
  {
    "role": "system",
    "content": "Use the following three demonstrations to learn the response format. Their stated rankings and decisions apply only to the demonstrations. For the real task, read its own map and legal action IDs."
  },
  {
    "role": "user",
    "content": "Format demonstration 1. Legal candidate IDs: 1, 2, 3. Demonstration map ordering: 2, current, 1, 3. Demonstration decision: execute candidate 2."
  },
  {
    "role": "assistant",
    "content": "Map-distance ranking to the goal, closest to farthest: 2 < current < 1 < 3.\nReason: Candidate 2 is legal and is the closest candidate to the goal.\n<action>2</action>"
  },
  {
    "role": "user",
    "content": "Format demonstration 2. Legal candidate IDs: 1, 2, 3, 4. Demonstration map ordering: 3 and 4 tie, then 1, then current, then 2. Demonstration decision: execute candidate 3."
  },
  {
    "role": "assistant",
    "content": "Map-distance ranking to the goal, closest to farthest: 3 = 4 < 1 < current < 2.\nReason: Candidate 3 is a legal closest candidate.\n<action>3</action>"
  },
  {
    "role": "user",
    "content": "Format demonstration 3. The current state exactly matches the complete goal. Demonstration decision: stop."
  },
  {
    "role": "assistant",
    "content": "Reason: The current state exactly matches the complete goal.\n<done/>"
  }
]
```


## 第二阶段候选比较：规则

```text
Compare only the two named items using their map distance to the goal. Return their two original identifiers separated by one space, nearest first. Either order is allowed for a distance tie. Do not output other identifiers or explanations.
```

## 第二阶段候选比较：问法

```text
This state has {N} legal candidates with their original action identifiers. Compare {A} and {B}. Return only these two identifiers, nearer to the goal first. The current and goal slots provide context.
```


## 第二阶段最近合法动作：规则

```text
Choose the legal successor nearest to the goal by map distance. Reply with its numeric action ID. If several moves tie, any of their IDs is correct.
```

## 第二阶段最近合法动作：问法

```text
Which legal move gives the smallest remaining distance?
Give the ID of the legal successor closest to the goal.
Choose the nearest successor among the {N} legal moves.
Return the action ID that leads closest to the goal.
Of the legal candidates, which one is nearest to the goal?
Select one move with minimum remaining map distance.
Using the map, choose the nearest legal successor.
Which candidate ID should be selected for minimum distance?
Identify a legal move whose successor is nearest to the goal.
Among the {N} legal moves, give one closest successor ID.
Return a legal candidate whose map distance to the goal is minimal.
Which legal action leads to a state closest to the goal on the map?
```

## 双向量地图提示（阶段二、三共用）

```text
Goal match and nearest legal move by map distance {tokA}
Map-distance order of current and legal successors, nearest to the goal first {tokB}
```

## 第三阶段最简输出：首项

```text
Use the supplied map. When not at the goal, report the single closest item among current and all candidate IDs. Write "Closest item to the goal by map distance: ITEMS." then <action>ID</action> for one legal action. Use < and = between ranked items. At the exact goal write "Current state matches the goal." then <done/>. Do not add reasons or other text.
```


## 第三阶段最简输出：最近合法动作

```text
Use the supplied map. When not at the goal, report the legal action whose successor is closest to the goal by map distance. Write "Closest legal action to the goal by map distance: ID." on the first line. On the second line write <action>ID</action> for the action to execute. At the exact goal write "Current state matches the goal." then <done/>. Do not add reasons or other text.
```

## 第三阶段最简输出：前32

```text
Use the supplied map. When not at the goal, report the closest 32 items in order (all items if fewer than 32) among current and all candidate IDs. Write "Map-distance ranking to the goal, closest to farthest: ITEMS." then <action>ID</action> for one legal action. Use < and = between ranked items. At the exact goal write "Current state matches the goal." then <done/>. Do not add reasons or other text.
```
