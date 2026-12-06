# 二阶魔方：任务文字与监督格式

LLM 侧采用六面 `2×2` 数字矩阵和动作前后示例；Q 编码器采用角块身份与朝向的 192 维独热输入。本文维护共享规则、每轮更新、完整计划输出和监督答案。

## 共享任务描述与规则

表示参考 [XoT 公开提示词](https://github.com/microsoft/Everything-of-Thoughts-XoT/blob/main/xot_all_in_one/xot/prompter/prompts/prompts_cube.py)：六面分别列出两行数字，0–5 是颜色类别。采用其一种复原配色：U=0、R=1、F=2、D=3、L=4、B=5。初始、当前和目标状态统一使用此格式。

当前地图使用 DBL 角块固定参考系，动作保持 U、U′、R、R′、F、F′ 六种四分之一转；不引入 XoT 的半转单步或 11 步上限。目标沿用本项目的明确目标状态。

```text
Find a valid sequence of turns from the initial cube state to the goal cube state, as short as you can.
Reaching the goal is the first priority; among valid solutions, prefer fewer moves.

Rules: This is a 2x2 cube with six faces: Upper (U), Front (F), Down (D), Left (L), Right (R), and Back (B).
Each face is shown as a 2x2 grid. Numbers 0 through 5 represent fixed sticker colors.
The cube's reference frame stays fixed; do not rotate the whole cube.
Allowed turns are U, U', R, R', F, and F'. A letter turns that face 90 degrees clockwise as viewed directly from outside that face; an apostrophe means counterclockwise.
Each quarter-turn costs one step. A 180-degree turn requires two quarter-turns.
Reach the goal cube state exactly.

Action examples: each example starts independently from the state below.
Do not apply these example turns in sequence.

[Before each example]
Upper:
0 0
0 0
Front:
2 2
2 2
Down:
3 3
3 3
Left:
4 4
4 4
Right:
1 1
1 1
Back:
5 5
5 5

[After U]
Upper:
0 0
0 0
Front:
1 1
2 2
Down:
3 3
3 3
Left:
2 2
4 4
Right:
5 5
1 1
Back:
4 4
5 5

[After U']
Upper:
0 0
0 0
Front:
4 4
2 2
Down:
3 3
3 3
Left:
5 5
4 4
Right:
2 2
1 1
Back:
1 1
5 5

[After R]
Upper:
0 2
0 2
Front:
2 3
2 3
Down:
3 5
3 5
Left:
4 4
4 4
Right:
1 1
1 1
Back:
0 5
0 5

[After R']
Upper:
0 5
0 5
Front:
2 0
2 0
Down:
3 2
3 2
Left:
4 4
4 4
Right:
1 1
1 1
Back:
3 5
3 5

[After F]
Upper:
0 0
4 4
Front:
2 2
2 2
Down:
1 1
3 3
Left:
4 3
4 3
Right:
0 1
0 1
Back:
5 5
5 5

[After F']
Upper:
0 0
1 1
Front:
2 2
2 2
Down:
4 4
3 3
Left:
4 0
4 0
Right:
3 1
3 1
Back:
5 5
5 5

Initial cube state:
{initial_cube_state}

Goal cube state:
{goal_cube_state}
```

六面矩阵与六种四分之一转示例参考 XoT；每个示例独立从同一复原状态出发，不是连续执行。教学示例在各组共用，不提供当前测试题的后继或解题轨迹。已核对这六个示例与当前角块环境的转移一致；[双向贴纸转换](../../../experiments/task_text_baselines/src/cube2.py)已通过随机状态往返检查。DBL 固定是内部参考系约束，不增加模型动作。

## 地图组／CoT 组：每轮环境更新

两组使用相同文字，初始规则与目标沿用首轮输入。当前状态使用上面的六面矩阵格式，转动历史来自环境实际执行结果。地图组额外获得当前／目标／六个真实后继 Q 槽位；无地图组不收 Q。

```text
[Environment update]
Current cube state:
{current_cube_state}
Actual executed actions: {executed_actions_or_none}
Legal next moves:
{local_id}: {turn}
...
Candidate numbers may change between turns; use only the numbers above.
[/Environment update]
```

`{turn}` 为 U、U'、R、R'、F、F' 之一。每轮列出六个候选；候选 ID 是本轮控制地址，不是固定的转动编号。执行后由环境更新真实状态，不采用模型自报的状态。

## SOTA 组／32B 组：输出格式

共享同一任务规则、六面表示和固定动作示例。一次输出完整剩余计划，无中途反馈；动作使用转动名称，不使用本轮候选 ID。

```text
Plan the complete remaining sequence from the current cube state and output it once. There is no intermediate feedback; the judge stops at the first illegal action.
Return only JSON with "actions" (an array of strings, each one of "U", "U'", "R", "R'", "F", or "F'") and "final_status" ("solved", "no_solution", or "unsolved"). Do not include any explanation or commentary outside the JSON.
Use "solved" when your sequence reaches the goal; if already at the goal, output an empty actions array. Use "no_solution" only when the goal is unreachable, not merely because you could not find a plan; otherwise use "unsolved".
```

格式示例（不对应上面的具体魔方）：

```json
{"actions":["R","U'","F"],"final_status":"solved"}
```

已在目标时输出 `{"actions":[],"final_status":"solved"}`。是否到达由环境执行验证，此组与地图／CoT 的逐轮反馈条件不同，结果中注明。

## 监督答案：排序／Reason／Action

地图组沿用积木的排序→简短 Reason→单步动作：

```text
Map-distance ranking to the goal, closest to farthest: {ranking}.
Reason: Turning {turn} is legal and leaves a cube state with one fewer turn needed to reach the goal.
<action>{local_id}</action>
```

排序包含六个候选和 `current`，按 Q 到目标的距离由近及远排列，用 `<`、`=` 表示远近与并列。动作正确性及“剩余最短步数减少一步”的依据由环境真值另行验证。

动作直接到达目标时：

```text
Reason: Turning {turn} is legal and reaches the goal cube state.
<action>{local_id}</action>
```

已在目标时：

```text
Reason: The current cube state exactly matches the goal; no further turn is needed.
<done/>
```

无地图 CoT 组直接去掉排序行，保留相同 Reason、动作和停止标签。以上均为简短 R＋A 监督，复原和任意可达目标共用文字格式，但数据与结果分别报告。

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
