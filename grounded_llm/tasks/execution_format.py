"""Minimal stage3 task answers on the existing complete-trajectory SFT contract."""

from dataclasses import replace
from pathlib import Path
import io, json, re
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from grounded_llm.core.reader.batching import collate_examples
from grounded_llm.core.reader.memory import CURRENT
from grounded_llm.core.reader.numbering import numbered_step
from grounded_llm.core.sft.transcript import encode_trajectory
from grounded_llm.core.sft.types import Demonstration, SupervisedTurn
from grounded_llm.tasks.blocks.protocol import parse_control
from grounded_llm.tasks.sequence_ranking import distance_groups
from grounded_llm.tasks.state_graph_sft import answer as graph_answer, prompt as graph_prompt
from grounded_llm.tasks.text import section_text

FIRST_HEADER = "Closest item to the goal by map distance: "
LEGAL_HEADER = "Closest legal action to the goal by map distance: "
RANK_HEADER = "Map-distance ranking to the goal, closest to farthest: "
MATCH = "Current state matches the goal.\n<done/>"


class LegalFirstConstraint:
    """Restrict the two generated IDs to the actual candidates for this turn."""

    def __init__(self, tokenizer, candidate_ids):
        self.eos = tokenizer.eos_token_id
        self.tokens = {}
        actions = {}

        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False)

        def add(root, tokens, terminal):
            branch = root
            for token in tokens[:-1]:
                branch = branch.setdefault(token, {})
            branch[tokens[-1]] = terminal

        for candidate in candidate_ids:
            prefix = f"{LEGAL_HEADER}{candidate}.\n<action>"
            suffix = f"{candidate}</action>"
            prefix_ids, suffix_ids = encode(prefix), encode(suffix)
            if prefix_ids + suffix_ids != encode(prefix + suffix):
                raise ValueError("Tokenizer cannot separate the ranking and action fields")
            add(self.tokens, prefix_ids, actions)
            add(actions, suffix_ids, {self.eos: {}})
        add(self.tokens, encode(MATCH), {self.eos: {}})

    def for_prompt(self, length):
        def allowed(_batch_id, input_ids):
            branch = self.tokens
            for token in input_ids[length:].tolist():
                branch = branch[token]
            return list(branch) or [self.eos]

        return allowed


def map_items(step, limit, legal_first=False):
    values = [step.current_map_distance, *step.candidate_map_distances]
    groups = distance_groups(values)
    if legal_first and limit != 1:
        raise ValueError("Nearest legal action requires a single output")
    order = sorted(range(int(legal_first), len(values)), key=lambda i: (groups[i], i))[:limit]
    names = lambda i: "current" if i == 0 else str(i)
    return "".join(
        ((" = " if groups[i] == groups[order[j - 1]] else " < ") if j else "") + names(i)
        for j, i in enumerate(order)
    )


def instruction(task, limit, legal_first=False):
    if legal_first:
        return section_text("blocks", "第三阶段最简输出：最近合法动作")
    # The output contract is task-independent; unseen tasks retain their own rules.
    if task not in ("blocks", "cube2", "puzzle8", "path", "bridge"):
        task = "blocks"
    return section_text(task, "第三阶段最简输出：首项" if limit == 1 else "第三阶段最简输出：前32")


def user_text(record, env, step, executed, limit, first, legal_first=False):
    candidates = "\n".join(f"{i}: {a}" for i, a in enumerate(step.candidate_actions, 1))
    update = (
        "[Environment update]\nCurrent state:\n"
        + step.current_text
        + "\nActual executed actions: "
        + str(executed or "(none)")
        + "\nLegal next moves:\n"
        + candidates
        + "\nCandidate numbers may change between turns; use only the numbers above.\n[/Environment update]"
    )
    return (
        record["initial_text"]
        + "\n\n"
        + instruction(record["task"], limit, legal_first)
        + "\n\n"
        + update
        if first
        else update
    )


def answer(step, chosen, limit, legal_first=False, certified=False):
    if step.done:
        return MATCH
    if chosen is None:
        raise ValueError("Nonterminal supervision requires a legal trajectory action")
    if certified:
        groups = distance_groups([step.current_map_distance, *step.candidate_map_distances])
        if (
            limit != 1
            or not 1 <= chosen < len(groups)
            or groups[chosen] != min(groups[int(legal_first) :])
        ):
            raise ValueError("Certified reference action must be a map-optimal first item")
        item = str(chosen)
    else:
        item = map_items(step, limit, legal_first)
    return (
        (LEGAL_HEADER if legal_first else FIRST_HEADER if limit == 1 else RANK_HEADER)
        + item
        + f".\n<action>{chosen}</action>"
    )


def strict_control(text, limit, n, legal_first=False):
    if text.strip() == MATCH:
        return None, None
    header = LEGAL_HEADER if legal_first else FIRST_HEADER if limit == 1 else RANK_HEADER
    match = re.fullmatch(
        re.escape(header) + r"(.+)\.\s*<action>([1-9][0-9]*)</action>", text.strip()
    )
    if not match:
        return None, "format"
    choice = int(match[2])
    items = re.split(r"\s*[<=]\s*", match[1])
    if (
        len(items) != min(limit, n + 1)
        or len(set(items)) != len(items)
        or (legal_first and "current" in items)
        or any(x != "current" and x not in set(map(str, range(1, n + 1))) for x in items)
        or not 1 <= choice <= n
    ):
        return None, "format"
    return choice, None


def reason_control(text, candidates):
    lines = text.strip().splitlines()
    if (
        len(lines) != 2
        or not lines[0].startswith("Reason:")
        or not lines[0][len("Reason:") :].strip()
    ):
        return None, "reason_format"
    return parse_control(text, candidates)


def action_control(text, limit, candidates, legal_first=False):
    """Score the explicit control independently of the model's ranking line."""
    choice, error = strict_control(text, limit, candidates, legal_first)
    if error is None:
        return choice, None
    return legal_action(text, candidates)


def legal_action(text, candidates):
    if text.count("<action") != 1 or text.count("</action>") != 1 or "<done" in text:
        return None, "format"
    match = re.search(r"<action>([1-9][0-9]*)</action>\s*$", text)
    if match and int(match[1]) <= candidates:
        return int(match[1]), None
    return None, "format"


def demo(record, steps, limit, seed, epoch, index, *, with_map=True, legal_first=False,
         distance_ranking=False):
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, index]))
    turns = []
    path = [steps[0].current]
    executed = []
    if len(steps) != len(record["reference_actions"]) + 1:
        raise ValueError("Complete trajectory snapshots missing")
    for step, physical in zip(steps, [*record["reference_actions"], None]):
        step = numbered_step(step, rng.permutation(len(step.candidate_actions)).tolist())
        order = rng.permutation(step.map_batch.vectors.shape[1]).tolist()
        batch = step.map_batch
        step = replace(
            step,
            map_batch=type(batch)(
                *(
                    getattr(batch, k)[:, order]
                    for k in ["vectors", "roles", "candidate_ids", "valid"]
                )
            ),
        )
        chosen = step.candidate_actions.index(physical) + 1 if physical is not None else None
        if with_map:
            text = answer(
                step, chosen, limit, legal_first, record.get("certified_map_action", False)
            )
            prompt = user_text(record, None, step, executed, limit, not turns, legal_first)
            parsed, error = strict_control(text, limit, len(step.candidate_actions), legal_first)
        else:
            text = graph_answer(step, chosen, with_map=False, distance_ranking=distance_ranking)
            prompt = graph_prompt(
                record["task"], record, step, executed, record["start"], not turns,
                with_map=False, distance_ranking=distance_ranking,
            )
            control_text = text.split("\n", 1)[1] if distance_ranking and chosen is not None else text
            parsed, error = reason_control(control_text, len(step.candidate_actions))
        assert error is None and parsed == chosen
        turns.append(SupervisedTurn(prompt, text, step, tuple(path), chosen))
        if chosen is not None:
            action, child = step.execute(chosen)
            executed.append(action)
            path.append(child)
    assert path[-1] == steps[-1].goal
    return Demonstration(tuple(turns), tuple(path), True)


def read_certified_steps(path):
    import zstandard

    raw = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)["steps"]


def collate_map_readout(examples, pad_token_id):
    timeline, inputs = collate_examples(examples, pad_token_id)
    distances, reached = [], []
    for _, steps in examples:
        for step in steps:
            slots = step.map_batch
            # IDs index the numbered distances even after map slots are shuffled.
            by_id = torch.tensor(
                (step.current_map_distance, *step.candidate_map_distances), dtype=torch.float64
            )
            slot_distances = by_id[slots.candidate_ids[0]]
            current_or_candidate = (slots.roles[0] == CURRENT) | (slots.candidate_ids[0] > 0)
            distances.append(
                slot_distances.masked_fill(~(slots.valid[0] & current_or_candidate), float("inf"))
            )
            reached.append(step.done)
    inputs["map_distances"] = pad_sequence(distances, batch_first=True, padding_value=float("inf"))
    inputs["map_reached"] = torch.tensor(reached, dtype=torch.bool)
    return timeline, inputs


class ExecutionRoutes(Dataset):
    deterministic_augmentation = True

    def __init__(self, path, config, tokenizer):
        self.path = Path(path)
        self.config = config
        self.tokenizer = tokenizer
        self.epoch = 0
        self.rows = json.loads((self.path / "dataset.json").read_text())["rows"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if "rush_scene" in row:
            from .rush_hour.scoped_routes import route_steps

            steps = route_steps(self.path.parent, row)
        elif "exercise_graph" in row:
            from .exercise_graph import graph_steps

            steps = graph_steps(self.path.parent, row)
        else:
            steps = read_certified_steps(self.path / "trajectories" / row["prepared_file"])
        format_spec = self.config["execution_format"]
        d = demo(
            row,
            steps,
            format_spec.get("output_limit"),
            self.config["seed"],
            self.epoch,
            index,
            with_map=self.config["baselines"]["execution"]["interface"]
            and not format_spec.get("task_only"),
            legal_first=format_spec.get("legal_action_first", False),
            distance_ranking=format_spec.get("distance_ranking", False),
        )
        return encode_trajectory(d, self.tokenizer, self.config["maximum_sequence_tokens"]), [
            t.step for t in d.turns
        ]
