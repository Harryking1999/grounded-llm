# 寻路：任务文字与监督格式

无地图组省去地图排序，保留相同 Reason 与动作格式。

## 共享任务描述与规则

各组共用以下描述与规则，合法动作由环境提供。

```text
Find a valid path from the initial node to the goal node, as short as you can.
Reaching the goal is the first priority; among valid solutions, prefer fewer moves.

Rules: The graph is undirected and unweighted. Nodes are numbered 0 through {max_node_id}.
An action move(from,to) moves from the current node to an adjacent node along a listed edge.
Each move costs one step.
Reach the goal node exactly.

Neighbors:
{adjacency_list}

Initial node: {initial_node}
Goal node: {goal_node}
```

## 地图组／CoT 组：每轮环境更新

使用真实当前节点、实际走过的节点序列和本轮全部合法邻居；不因历史访问过滤候选。地图组额外获得当前／目标／合法后继 Q 槽位，目标与邻接表沿用首轮文本。

```text
[Environment update]
Current node: {current_node}
Actual executed path: [{visited_nodes_in_order}]
Legal next moves:
{local_id}: move({current_node},{next_node})
...
Candidate numbers may change between turns; use only the numbers above.
[/Environment update]
```

## SOTA 组／32B 组：输出格式

共享同一任务描述与规则，一次输出完整剩余计划，无中途反馈。

```text
Plan the complete remaining sequence from the current node and output it once. There is no intermediate feedback; the judge stops at the first illegal action.
Return JSON with "actions" (an array of objects with integer "from" and "to" fields) and "final_status" ("solved", "no_solution", or "unsolved").
Use "solved" when your sequence reaches the goal; if already at the goal, output an empty actions array. Use "no_solution" only when the goal is unreachable, not merely because you could not find a plan; otherwise use "unsolved".
```

## 监督答案：排序／Reason／Action

### 地图组：已确认

```text
Map-distance ranking to the goal, closest to farthest: {ranking}.
Reason: Moving from {from} to {to} is legal and leaves a route to the goal with one fewer move needed.
<action>{local_id}</action>
```

排序沿用积木：最近的至多 10 个候选加 `current`，用 `<`、`=` 表示远近与并列。地图排序来自选定 Q，环境裁判另外验证动作与依据。

动作直接到达目标时，Reason 改为：

```text
Reason: Moving from {from} to {to} is legal and reaches the goal node.
```

已在目标时：

```text
Reason: The current node is the goal; no further move is needed.
<done/>
```

### 无地图 CoT 组

使用上面相同的 Reason、到达句式和停止答案，只去掉地图排序行，即 R→A。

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


## 第二阶段序列排序：前缀规则

```text
Compare current and every legal candidate by remaining map distance to goal. Output only the requested closest items, from closest to farthest.
Return only current or candidate IDs separated by spaces, with no explanation or repeated items.
Include current only if it belongs in the requested prefix. Do not include goal as a separate item.
```


## 第二阶段序列排序：前缀问法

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

## 两阶段直接执行：排序控制 few-shot

沿用阶段二排序输入和输出格式，额外给出三个格式示例。控制器执行生成排序中的首个候选 ID，环境相等检查终止；该条件测动作到达，不把环境终止记为模型学会停止。原生动作／停止标签的 few-shot 条件另报。

```text
[
  {
    "role": "system",
    "content": "The following demonstrations show the existing ranking format. Output only the ordered current/candidate items separated by spaces. Demonstration order information applies only to that demonstration. The controller executes the first numeric candidate in the real ranking; the environment checks whether the goal has been reached."
  },
  {
    "role": "user",
    "content": "Format demonstration: three candidates, IDs 1 to 3. Example order from nearest to farthest is candidate 2, current, candidate 1, candidate 3."
  },
  {
    "role": "assistant",
    "content": "2 current 1 3"
  },
  {
    "role": "user",
    "content": "Format demonstration: four candidates, IDs 1 to 4. Candidates 3 and 4 tie for nearest, then 1, then current, then 2. Either order within a tie is allowed."
  },
  {
    "role": "assistant",
    "content": "3 4 1 current 2"
  },
  {
    "role": "user",
    "content": "Format demonstration: one candidate with ID 1. Current is closer than candidate 1."
  },
  {
    "role": "assistant",
    "content": "current 1"
  }
]
```


## 第三阶段最简输出：首项

```text
Use the supplied map. When not at the goal, report the single closest item among current and all candidate IDs. Write "Closest item to the goal by map distance: ITEMS." then <action>ID</action> for one legal action. Use < and = between ranked items. At the exact goal write "Current state matches the goal." then <done/>. Do not add reasons or other text.
```


## 第三阶段最简输出：前32

```text
Use the supplied map. When not at the goal, report the closest 32 items in order (all items if fewer than 32) among current and all candidate IDs. Write "Map-distance ranking to the goal, closest to farthest: ITEMS." then <action>ID</action> for one legal action. Use < and = between ranked items. At the exact goal write "Current state matches the goal." then <done/>. Do not add reasons or other text.
```
