# 手电过桥：任务文字与监督格式

规则采用 [Backhouse 与 Truong 的手电过桥问题](https://people.cs.nott.ac.uk/psarb2/papers/abstract.html)的容量2情形。当前六人时间组合是本项目诊断场景。

以下定义正式文字协议。完整计划裁判与逐轮SFT适配分别维护；地图采用范围见同任务Qmap/selection.json，训练进展不在协议中维护。

## 共享任务描述与规则

```text
Find a valid sequence of crossings from the initial configuration to the goal configuration, with as little total crossing time as you can.
Reaching the goal is the first priority; among valid solutions, prefer less total crossing time.

Rules: There are {people_count} people, numbered from 0 to {max_person_id}, two banks (left and right), and one torch.
Each person has a fixed crossing time. In one action, one or two distinct people cross together with the torch.
All travellers must start on the same bank as the torch. After crossing, the travellers and the torch are on the opposite bank.
A crossing costs the maximum crossing time among its travellers. The same rules apply in both directions.
Reach the goal with every person and the torch on the right bank.
Use at most {action_limit} actions.

Crossing times (person ID: time units):
{crossing_times}

Initial configuration:
Left bank: {initial_left}
Right bank: {initial_right}
Torch bank: {initial_torch}

Goal configuration:
Left bank: []
Right bank: {all_people}
Torch bank: right
```

过桥以总时间为成本，不能用最少动作替代。地图距离排序仍表示后继到目标的剩余成本；选动作需加上本次过桥耗时，不能直接把后继距离最小的动作作为标签。

## 完整目标规则

```text
Find a minimum-total-time sequence of crossings from the initial configuration to the complete goal.
There are {people_count} people, numbered from0, two banks and one torch.
One or two distinct people cross with the torch. All travellers must be on the torch bank.
The travellers and torch move to the other bank. Cost is the maximum traveller time.
The same rules apply in either direction. Match EVERY person's bank and the torch bank exactly.
Use at most {action_limit} actions. A local candidate is the listed group of person IDs.
Person ID: crossing time
{crossing_times}
Initial configuration:
{initial_configuration}
Complete goal configuration:
{goal_configuration}
```

## 地图组／CoT 组：每轮环境更新

两组共享规则、真实当前状态、实际动作历史与全部合法动作。地图组额外获得当前／目标条件／合法真实后继的Q槽位；精确距离、参考解和死路标签不进入模型文字。

```text
[Environment update]
Current configuration:
Left bank: {current_left}
Right bank: {current_right}
Torch bank: {current_torch}
Actual executed actions: {executed_actions_or_none}
Legal next moves:
{local_id}: cross({person_ids}); crossing time: {immediate_cost}
...
Candidate numbers may change between turns; use only the numbers above.
[/Environment update]
```

## SOTA 组／32B 组：输出格式

```text
Plan the complete remaining sequence from the current state and output it once. There is no intermediate feedback; the judge stops at the first illegal action.
Return JSON with "actions" (an array of arrays; each action contains one or two distinct integer person IDs) and "final_status" ("solved", "no_solution", or "unsolved").
Use "solved" when your sequence reaches the goal; if already at the goal, output an empty actions array. Use "no_solution" only when the goal is unreachable, not merely because you could not find a plan; otherwise use "unsolved".
```

沿用既有完整计划条件：无工具和中途反馈，不要求逐步状态报告。完成、最优成本与格式分别记录。模型和token预算以实验配置为准。

## 监督答案：排序／Reason／Action

```text
Map-distance ranking to the goal, closest to farthest: {ranking}.
Reason: Crossing with people {person_ids} is legal and preserves a minimum-total-time route to the goal.
<action>{local_id}</action>
```

排序包含最近的至多10个候选及`current`，用`<`、`=`表示远近和并列。排序由实际冻结Q生成，上述Reason仅在裁判已验证相应事实时作为监督模板；数据须通过对应实验的认证。无地图CoT组只删除排序行，保留相同Reason和控制标签。

直接到达目标时：

```text
Reason: Crossing with people {person_ids} is legal and reaches the goal configuration.
<action>{local_id}</action>
```

已经完成时：

```text
Reason: The current configuration exactly matches the goal; no further crossing is needed.
<done/>
```

## 完整计划结构说明例

下例对应本任务[data/example.json](../data/example.json)，只说明格式。

```json
{
  "actions": [
    [
      0,
      1
    ],
    [
      0
    ],
    [
      2,
      3
    ],
    [
      1
    ],
    [
      0,
      1
    ]
  ],
  "final_status": "solved"
}
```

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
