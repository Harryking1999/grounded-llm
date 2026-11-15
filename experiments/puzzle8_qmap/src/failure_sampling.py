"""Training-only wrong forks, basin-weighted exits and exact multistep closure."""
import json
import numpy as np
import torch
from grounded_llm.core.qmap.model import distance as q_distance
from grounded_llm.core.qmap.sampling import CoverageSampler

from grounded_llm.tasks.puzzle8.graph_data import GraphData
from .checkpoint_audit import cycle_ranking
from grounded_llm.tasks.puzzle8.policy_audit import resolve


class FailureGraphData(GraphData):
    def __init__(self, env, data, options, rng, out, repair, protected_queries=None):
        super().__init__(env, data, options, rng, out, repair["structure_cache"])
        self.repair = repair
        self.out = out
        self.repair_restore = self.repair_middle = None
        self.restore_weights = None
        self.middle_weights = None
        self.repair_seen = {key: set() for key in ("huber", "forks", "candidates")}
        self.repair_draws = {key: 0 for key in ("huber", "forks", "candidates", "optimal_transitions")}
        self.repair_distances = {key: np.zeros(env.diameter + 1, dtype=np.int64)
                                 for key in ("huber", "forks")}
        self.mine_round = 0
        self.retention_restore = self.retention_middle = None
        self.retention_weights_restore = self.retention_weights_middle = None
        self.retention_draws = 0
        self.repair_goals_seen = set()
        self.repair_goal_draws = np.zeros(env.size, dtype=np.int64)
        self._retention_encoded = {}
        self._retention_metrics = {}
        self.anchors = repair.get('canonical_anchors')
        if self.anchors:
            _, targets = env.goal_frame(self.anchors, self.anchors)
            if list(targets) != self.anchors or 0 not in self.anchors or np.isin(self.anchors, self.protected).any():
                raise ValueError('Canonical goals must be unprotected representatives of the blank positions')
            self.anchor_weights = np.asarray(repair['canonical_weights'], dtype=float)
            if len(self.anchor_weights) != len(self.anchors) or min(self.anchor_weights) <= 0:
                raise ValueError('Each canonical goal needs a positive sampling weight')
            self.anchor_weights /= self.anchor_weights.sum()
            self.anchor_allowed, self.anchor_pools, self.anchor_samplers = {}, {}, {}
            children = env.next
            for anchor in self.anchors:
                allowed = self.allowed.copy()
                if protected_queries is not None:
                    rows = protected_queries[protected_queries[:, 1] == anchor]
                    allowed[rows[:, 0]] = False
                complete = allowed & ((children < 0) | allowed[np.maximum(children, 0)]).all(-1)
                self.anchor_allowed[anchor] = complete
                pool = np.flatnonzero(complete & (np.arange(env.size) != anchor))
                self.anchor_pools[anchor] = pool
                self.anchor_samplers[anchor] = {kind: CoverageSampler(env.distance(pool, anchor), rng, len(pool), .75)
                                                for kind in ('pair', 'rank')}
        self.symmetry = repair.get('symmetry_replay')
        if self.symmetry:
            anchor = self.symmetry['anchor']
            if anchor not in (self.anchors or []) or not 0 < self.symmetry['fraction'] <= 1:
                raise ValueError('Symmetry replay requires an eligible anchor and a positive quota')
            self.symmetry_maps = self.goal_preserving_maps(anchor)
            self.symmetry_eligible = self.anchor_allowed[anchor][self.symmetry_maps].all(axis=0)
            if not self.symmetry_eligible.any():
                raise ValueError('No complete, unprotected symmetry groups')
            self.symmetry_groups = {'huber': 0, 'forks': 0}

    def goal_preserving_maps(self, anchor):
        env = self.env
        board = env.positions[anchor]
        blank = int(np.argmin(board))
        states = np.arange(env.size)
        exact = env.distance(states, anchor)
        valid = env.next >= 0
        mappings = []
        for frame in env._board_frames:
            if frame[blank] != blank:
                continue
            labels = np.empty(9, dtype=np.int8)
            labels[board[frame]] = board
            mapped = np.fromiter((env.index[tuple(row)] for row in labels[env.positions[:, frame]]),
                                 dtype=np.int32, count=env.size)
            mapped_children = np.where(valid, mapped[np.maximum(env.next, 0)], -1)
            if (mapped[anchor] != anchor or not np.array_equal(env.distance(mapped, anchor), exact)
                    or not np.array_equal(np.sort(mapped_children, axis=1), np.sort(env.next[mapped], axis=1))):
                raise ValueError('A proposed symmetry changed exact distances or legal successors')
            mappings.append(mapped)
        return np.stack(mappings)

    def apply_symmetry_replay(self, rows, steps, failure_slice, key):
        slots = np.arange(len(rows))[failure_slice]
        slots = slots[(rows[slots, 1] == self.symmetry['anchor']) & self.symmetry_eligible[rows[slots, 0]]]
        width = len(self.symmetry_maps)
        groups = int(len(slots) * self.symmetry['fraction']) // width
        if groups:
            chosen = self.rng.choice(slots, groups * width, replace=False).reshape(groups, width)
            parents = rows[chosen[:, 0], 0].copy()
            rows[chosen, 0] = self.symmetry_maps[:, parents].T
            steps[chosen] = 0
            self.symmetry_groups[key] += groups

    def retained_states(self, model, features, goal, children, legal, truth):
        paths = self.repair.get("retention_restore_checkpoint" if goal == 0 else "retention_checkpoint")
        if paths is None:
            return None, None
        if isinstance(paths, str):
            paths = [paths]
        within_any = np.zeros(self.env.size, dtype=bool)
        solved_correct_any = within_any.copy()
        for path in dict.fromkeys(paths):
            if path not in self._retention_encoded:
                from .checkpoint_audit import load_model
                reference = load_model(torch.load(path, map_location=features.device, weights_only=False), features.device)
                self._retention_encoded[path] = torch.cat([reference.encode(part) for part in features.split(8192)])
                self._retention_metrics[path] = (reference.metric, reference.group_size)
            encoded = self._retention_encoded[path]
            heights = q_distance(encoded, encoded[int(goal)], *self._retention_metrics[path]).cpu().numpy()
            pointer = self.env.next[np.arange(self.env.size), np.where(legal, heights[children], np.inf).argmin(-1)]
            pointer[goal] = goal
            jump = pointer.copy()
            length = np.ones(self.env.size, dtype=np.int64)
            length[goal] = 0
            for _ in range(self.env.size.bit_length()):
                length, jump = length + length[jump], jump[jump]
            within = (jump == goal) & (length <= 62)
            correct = self.env.distance(pointer, goal) == truth - 1
            within_any |= within
            solved_correct_any |= within & correct
        # References select training contexts only. Labels and every candidate
        # still come from the original exact oracle; no teacher scores enter loss.
        return within_any, solved_correct_any

    @torch.no_grad()
    def mine(self, model, features, state):
        encoded = torch.cat([model.encode(part) for part in features.split(8192)])
        known = np.unique(self.data["tasks_train"][:, 1])
        goal_pool = self.sources
        if 'goal_id_range' in self.repair:
            first, last = self.repair['goal_id_range']
            goal_pool = goal_pool[(goal_pool >= first) & (goal_pool <= last)]
        fresh = self.rng.choice(goal_pool, self.repair["fresh_goals_per_refresh"], replace=False)
        focused = np.asarray(self.repair.get('focus_goals', []), dtype=np.int64)
        if np.any((focused < 0) | (focused >= self.env.size)) or np.isin(focused, self.protected).any():
            raise ValueError('Focused goals must be valid training goals')
        goals = (self.anchors if self.anchors else
                 np.setdiff1d(np.unique(np.r_[known, fresh, focused, 0]), self.protected).tolist())
        middle, middle_weights, focused_basins = [], [], {}
        retention = {"restore": [], "middle": []}
        retained_weights = {"restore": [], "middle": []}
        legal = self.env.next >= 0
        children = np.maximum(self.env.next, 0)
        for goal in goals:
            allowed = self.anchor_allowed[goal] if self.anchors else self.allowed
            height = model.distance(encoded, encoded[int(goal)]).cpu().numpy()
            scores = np.where(legal, height[children], np.inf)
            chosen = self.env.next[np.arange(self.env.size), scores.argmin(-1)]
            truth = self.env.distance(np.arange(self.env.size), int(goal))
            wrong = allowed & (truth > 0) & (self.env.distance(chosen, int(goal)) != truth - 1)
            within, correct = self.retained_states(model, features, int(goal), children, legal, truth)
            degree = legal.sum(-1)
            if within is not None:
                retention_margin = self.repair.get("retention_max_margin")
                if retention_margin is not None:
                    optimal = legal & (self.env.distance(children, int(goal)) == truth[:, None] - 1)
                    good = np.where(optimal, scores, np.inf).min(axis=1)
                    bad = np.where(legal & ~optimal, scores, np.inf).min(axis=1)
                    fragile = np.isfinite(good) & (bad <= good + retention_margin)
                family = "restore" if int(goal) == 0 else "middle"
                for distance in range(1, self.env.diameter + 1):
                    for branches in np.unique(degree):
                        for lost in (False, True):
                            pool = np.flatnonzero(allowed & within & correct & (truth == distance) &
                                                  (degree == branches) & (wrong == lost))
                            if retention_margin is not None and not lost:
                                pool = pool[fragile[pool]]
                            if len(pool):
                                take = self.rng.choice(pool, min(len(pool), self.repair["errors_per_distance_degree"]),
                                                       replace=False)
                                retention[family].append(np.column_stack((take, np.full(len(take), goal))))
                                retained_weights[family].extend([4. if lost else 1.] * len(take))
            if int(goal) == 0:
                parents = np.flatnonzero(wrong)
                if not len(parents):
                    parents = self.anchor_pools[0] if self.anchors else self.parents[self.parents != 0]
                self.repair_restore = np.column_stack((parents, np.zeros(len(parents), dtype=int)))
                weights = np.ones(self.env.size)
                for cycle in cycle_ranking(self.env, state):
                    for star in cycle["stars"]:
                        weights[star["parent"]] += np.log1p(cycle["basin_states"])
                self.restore_weights = weights[parents] / weights[parents].sum()
                continue
            weights = np.ones(self.env.size)
            if self.repair.get('focus_cycle_weighting') and int(goal) in focused:
                pointer = chosen.copy();pointer[goal] = goal
                _, within, _ = resolve(pointer, 62, goal=int(goal))
                cycles = cycle_ranking(self.env, dict(pointer=pointer, within=within, height=height), goal=int(goal))
                focused_basins[str(goal)] = [c['basin_states'] for c in cycles[:8]]
                for cycle in cycles:
                    for star in cycle['stars']:
                        weights[star['parent']] += np.log1p(cycle['basin_states'])
            # Equal quotas per distance and branch degree avoid overwhelming
            # the replay pool with the most common long or easy contexts.
            for distance in range(1, self.env.diameter + 1):
                for branches in np.unique(degree):
                    pool = np.flatnonzero(wrong & (truth == distance) & (degree == branches))
                    if len(pool):
                        quota = min(len(pool), self.repair["errors_per_distance_degree"])
                        if self.repair.get('prioritize_cycle_exits') and int(goal) in focused:
                            priority = pool[weights[pool] > 1]
                            priority = priority[np.argsort(-weights[priority], kind='stable')[:quota // 2]]
                            other = np.setdiff1d(pool, priority, assume_unique=True)
                            take = np.r_[priority, self.rng.choice(other, quota - len(priority), replace=False)]
                        else:
                            take = self.rng.choice(pool, quota, replace=False)
                        middle.append(np.column_stack((take, np.full(len(take), goal))))
                        middle_weights.append(weights[take])
        for family in ("restore", "middle"):
            if retention[family]:
                setattr(self, f"retention_{family}", np.concatenate(retention[family]))
                weights = np.asarray(retained_weights[family])
                setattr(self, f"retention_weights_{family}", weights / weights.sum())
        fallback = np.asarray([g for g in goals if g != 0])
        fallback_rows = (np.asarray([[self.anchor_pools[g][0], g] for g in fallback])
                         if self.anchors else
                         np.column_stack((self.parents[:1], fallback[-1:] if len(fallback) else self.sources[-1:])))
        self.repair_middle = (np.concatenate(middle) if middle else
                              fallback_rows)
        self.middle_weights = None
        if self.repair.get('focus_cycle_weighting'):
            weights = np.concatenate(middle_weights) if middle_weights else np.ones(len(self.repair_middle))
            self.middle_weights = weights / weights.sum()
        self.mine_round += 1
        result = {"mine_round": self.mine_round, "training_goals": goals,
                  "protected_goals": self.protected.tolist(), "restoration_error_contexts": len(self.repair_restore),
                  "intermediate_error_contexts": len(self.repair_middle),
                  "focused_cycle_basins": focused_basins,
                  "scope": "Exact training-only wrong action rankings; full candidate sets remain unchanged; no test failures enter replay"}
        (self.out / f"failure_pool_{self.mine_round:04d}.json").write_text(json.dumps(result, indent=2) + "\n")

    def repair_rows(self, count, ranking):
        restore = round(count * self.repair["restoration_fraction"])
        retained = []
        counts = []
        for family, total in (("restore", restore), ("middle", count - restore)):
            pool = getattr(self, f"retention_{family}")
            keep = round(total * self.repair.get("retention_fraction", 0)) if pool is not None else 0
            if keep:
                weights = getattr(self, f"retention_weights_{family}")
                retained.append(pool[self.rng.choice(len(pool), keep, p=weights)])
            counts.append(total - keep)
            self.retention_draws += keep
        a = self.repair_restore[self.rng.choice(len(self.repair_restore), counts[0], p=self.restore_weights)]
        middle_ids = (self.rng.integers(len(self.repair_middle), size=counts[1]) if self.middle_weights is None else
                      self.rng.choice(len(self.repair_middle), size=counts[1], p=self.middle_weights))
        b = self.repair_middle[middle_ids]
        focus_count = round(counts[1] * self.repair.get('focus_fraction', 0))
        if not 0 <= focus_count <= counts[1]:
            raise ValueError('Focused fraction must be between zero and one')
        if focus_count:
            use = np.isin(self.repair_middle[:, 1], self.repair['focus_goals'])
            focused = self.repair_middle[use]
            if len(focused):
                weights = self.middle_weights[use] if self.middle_weights is not None else None
                ids = (self.rng.integers(len(focused), size=focus_count) if weights is None else
                       self.rng.choice(len(focused), size=focus_count, p=weights/weights.sum()))
                b[:focus_count] = focused[ids]
        rows = np.concatenate((a, b, *retained)).copy()
        levels = np.asarray(self.repair["descendant_steps"])
        steps = levels[self.rng.integers(len(levels), size=count)]
        if self.repair.get("direct_retention_replay"):
            steps[len(a) + len(b):] = 0
        key = "forks" if ranking else "huber"
        if self.symmetry:
            self.apply_symmetry_replay(rows, steps, slice(len(a), len(a) + len(b)), key)
        for depth in range(int(steps.max(initial=0))):
            children = self.env.next[rows[:, 0]]
            distances = self.env.distance(rows[:, 0], rows[:, 1])
            labels = self.env.distance(np.maximum(children, 0), rows[:, 1, None])
            good = (children >= 0) & (labels == distances[:, None] - 1)
            good &= self.allowed[np.maximum(children, 0)] & (children != rows[:, 1, None])
            if self.anchors:
                for anchor in self.anchors:
                    at_goal = rows[:, 1] == anchor
                    good[at_goal] &= self.anchor_allowed[anchor][np.maximum(children[at_goal], 0)]
            active = (depth < steps) & (distances > 1) & good.any(-1)
            random = self.rng.random(good.shape)
            random[~good] = -1
            rows[active, 0] = children[active, random[active].argmax(-1)]
            self.repair_draws["optimal_transitions"] += int(active.sum())
        self.repair_draws[key] += count
        self.repair_seen[key].update((rows[:, 0].astype(np.int64) * self.env.size + rows[:, 1]).tolist())
        self.repair_goals_seen.update(np.unique(rows[:, 1]).tolist())
        np.add.at(self.repair_goal_draws, rows[:, 1], 1)
        self.repair_distances[key] += np.bincount(self.env.distance(rows[:, 0], rows[:, 1]),
                                                minlength=self.env.diameter + 1)
        if ranking:
            children = self.env.next[rows[:, 0]]
            keys = children.astype(np.int64) * self.env.size + rows[:, 1, None]
            self.repair_seen["candidates"].update(keys[children >= 0].tolist())
            self.repair_draws["candidates"] += int((children >= 0).sum())
        return rows

    def graph(self, count, ranking):
        take = round(count * self.repair["graph_fraction"])
        if self.anchors:
            draws = []
            for anchor, size in zip(self.anchors, self.rng.multinomial(count - take, self.anchor_weights)):
                if not size:
                    continue
                sampler = self.anchor_samplers[anchor]['rank' if ranking else 'pair']
                source = self.anchor_pools[anchor][sampler.draw(int(size))]
                self.seen_sources[source] = self.seen_goals[anchor] = True
                draws.append(np.column_stack((source, np.full(len(source), anchor))))
            return np.concatenate([*draws, self.repair_rows(take, ranking)]).astype(np.int32)
        return np.concatenate((super().graph(count - take, ranking), self.repair_rows(take, ranking)))

    def pairs(self, count):
        if not self.anchors:
            return super().pairs(count)
        rows = self.graph(count, False)
        labels = self.env.distance(rows[:, 0], rows[:, 1])
        self.pair_distance_draws += np.bincount(labels, minlength=len(self.pair_distance_draws))
        return np.column_stack((rows, labels))

    def tasks(self, count):
        if not self.anchors:
            return super().tasks(count)
        rows = self.graph(count, True)
        children = self.env.next[rows[:, 0]]
        labels = np.where(children >= 0, self.env.distance(np.maximum(children, 0), rows[:, 1, None]),
                          self.env.diameter + 1).astype(np.int8)
        self.candidate_distance_draws += np.bincount(labels[children >= 0], minlength=len(self.candidate_distance_draws))
        return rows, children, labels

    def state_dict(self):
        result = super().state_dict()
        result["failure_repair"] = {"restore": self.repair_restore, "middle": self.repair_middle,
            "weights": self.restore_weights, "seen": self.repair_seen, "draws": self.repair_draws,
            "distances": self.repair_distances, "mine_round": self.mine_round}
        result["failure_repair"]["goals_seen"] = self.repair_goals_seen
        result["failure_repair"]["goal_draws"] = self.repair_goal_draws
        result["failure_repair"]["middle_weights"] = self.middle_weights
        result["failure_repair"]["retention"] = {"restore": self.retention_restore,
            "middle": self.retention_middle, "weights_restore": self.retention_weights_restore,
            "weights_middle": self.retention_weights_middle, "draws": self.retention_draws}
        if self.anchors:
            result['anchor_sampling'] = {a: {k: s.state_dict() for k, s in group.items()}
                                         for a, group in self.anchor_samplers.items()}
        if self.symmetry:
            result['symmetry_groups'] = self.symmetry_groups.copy()
        return result

    def load_state_dict(self, state):
        super().load_state_dict(state)
        if self.symmetry:
            self.symmetry_groups = state['symmetry_groups'].copy()
        if self.anchors:
            for anchor, group in state['anchor_sampling'].items():
                for kind, sampler in group.items():
                    self.anchor_samplers[anchor][kind].load_state_dict(sampler)
        if "failure_repair" in state:
            repair = state["failure_repair"]
            self.repair_restore, self.repair_middle = repair["restore"], repair["middle"]
            self.restore_weights, self.repair_seen = repair["weights"], repair["seen"]
            self.middle_weights = repair.get('middle_weights')
            self.repair_draws, self.repair_distances = repair["draws"], repair["distances"]
            self.mine_round = repair["mine_round"]
            self.repair_goals_seen = repair.get("goals_seen")
            self.repair_goal_draws = repair.get('goal_draws', np.zeros(self.env.size, dtype=np.int64))
            if self.repair_goals_seen is None:
                self.repair_goals_seen = {k % self.env.size for k in self.repair_seen["huber"]}
            if "retention" in repair:
                kept = repair["retention"]
                self.retention_restore, self.retention_middle = kept["restore"], kept["middle"]
                self.retention_weights_restore, self.retention_weights_middle = kept["weights_restore"], kept["weights_middle"]
                self.retention_draws = kept["draws"]

    def report(self):
        result = super().report()
        result["failure_repair"] = {"draws": self.repair_draws,
            "distinct": {key: len(value) for key, value in self.repair_seen.items()},
            "distance_draws": {key: value.tolist() for key, value in self.repair_distances.items()},
            "mine_round": self.mine_round,
            "old_success_context_draws": self.retention_draws,
            "distinct_training_goals_gradient_exposed": len(self.repair_goals_seen),
            "scope": "Global single sampler across replicas; exact distinct replay relations, overlapping original streams; candidate appearance is not nonzero score gradient"}
        if 'goal_id_range' in self.repair:
            first, last = self.repair['goal_id_range']
            pool = self.sources[(self.sources >= first) & (self.sources <= last)]
            result['failure_repair']['goal_family'] = dict(
                available=len(pool), exposed=int((self.repair_goal_draws[pool] > 0).sum()),
                minimum_draws_since_counter_added=int(self.repair_goal_draws[pool].min()),
                focus_goal_draws={str(g):int(self.repair_goal_draws[g]) for g in self.repair.get('focus_goals',[])})
        if self.anchors:
            result['canonical_anchors'] = {
                str(a): dict(eligible_parents=len(self.anchor_pools[a]), replay_draws=int(self.repair_goal_draws[a]),
                             coverage_passes={k: s.passes for k, s in self.anchor_samplers[a].items()})
                for a in self.anchors}
        if self.symmetry:
            result['symmetry_replay'] = dict(anchor=self.symmetry['anchor'], frames=len(self.symmetry_maps),
                complete_eligible_parents=int(self.symmetry_eligible.sum()), groups=self.symmetry_groups.copy())
        return result
