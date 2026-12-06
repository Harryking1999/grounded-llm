# 抽象地图练习

## 初始说明

```text
Start at {start} and reach {goal}. Use the legal move list and the map each turn.
Navigate from {start} to {goal} using the map and the currently available moves.
Your starting state is {start}. The destination is {goal}. Follow the map one legal move at a time.
Move from {start} until you reach {goal}. Read the new action list after every move.
You are at {start} and need to get to {goal}. Use the current map information to choose a legal move.
Find your way from {start} to {goal}. The environment shows your state and moves at each turn.
Reach the target state {goal} from {start} by following the map through legal successor states.
Begin at {start}. Make one legal move per turn until the state matches {goal}.
```

## 地图关系问答：回答格式

```text
Answer only Yes or No.
```

## 地图关系问答：到达

```text
Is current the same state as goal?
Does current match the goal state?
Do current and goal represent the same state?
Has the current state reached the goal?
```

## 地图关系问答：远近

```text
Is {left} closer to goal than {right}?
Does {left} have a shorter remaining distance to goal than {right}?
Is {right} farther from goal than {left}?
Does {left} lie nearer the goal than {right}?
```
