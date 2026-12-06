"""Train and read a token map in the goal's physical vertex coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json, atomic_save
from grounded_llm.core.qmap.model import soft_rank_loss
from grounded_llm.tasks.token_swapping.qmap import TokenEncoder
from grounded_llm.tasks.token_swapping.relation_data import TokenCorpus, rank
from .relation_evaluate import evaluate
from .token_branches import permitted


def training_poses(corpus, partition, reserved, rng):
    """Witness one permitted physical decision per nonidentity orbit."""
    allowed = np.flatnonzero(partition == 0)
    goals = np.full(corpus.size, -1, dtype=np.int32)
    for start in range(1, corpus.size, 32768):
        todo = np.arange(start, min(start + 32768, corpus.size))
        for _ in range(256):
            if not len(todo):
                break
            goal = rng.choice(allowed, len(todo))
            source = rank(np.take_along_axis(corpus.states[goal], corpus.states[todo], axis=1))
            ok = permitted(
                corpus, {"reserved_relations": reserved}, partition, np.column_stack((source, goal))
            )
            goals[todo[ok]] = goal[ok]
            todo = todo[~ok]
        if len(todo):
            raise RuntimeError("Could not establish a training-allowed physical representative")
    return goals


def full_policy(scores, children, true_distance, horizon):
    """Score alone chooses edges. Pointer doubling measures arrivals within the horizon."""
    n = len(scores)
    next_state = np.empty(n, dtype=np.int32)
    for start in range(0, n, 65536):
        end = min(start + 65536, n)
        candidates = children[start:end]
        next_state[start:end] = candidates[np.arange(end - start), scores[candidates].argmin(1)]
    next_state[0] = 0
    shortest = true_distance[next_state[1:]].astype(int) + 1 == true_distance[1:]
    reached = np.arange(n, dtype=np.int32)
    jump = next_state
    steps = horizon
    while steps:
        if steps & 1:
            reached = jump[reached]
        steps >>= 1
        if steps:
            jump = jump[jump]
    return dict(
        nonidentity=n - 1,
        arrived=int((reached[1:] == 0).sum()),
        horizon=horizon,
        shortest_first=int(shortest.sum()),
        mae=float(np.abs(scores - true_distance).mean()),
    )


def train(config, out, commit, device):
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / "config.json", config)
    root = Path(config["data"]["prepared_from"])
    corpus = TokenCorpus(root / "graphs")
    opts = config["training"]
    with np.load(root / "relations.npz") as archive:
        data = {k: archive[k] for k in archive.files if not k.endswith("_train")}
        if "training_goal_pool" in data:
            raise ValueError("The full-orbit trainer expects unrestricted training goal identities")
        banks = []
        if opts.get("prepared_rows_only"):
            for key in ("pairs_train", "tasks_train"):
                pairs = archive[key]
                banks.append(
                    np.unique(
                        np.concatenate(
                            [
                                corpus.relative_ids(*chunk.T)
                                for chunk in np.array_split(pairs, max(1, len(pairs) // 32768))
                            ]
                        )
                    )
                )
    torch.set_num_threads(opts["cpu_threads"])
    rng = np.random.default_rng(config["seed"])
    torch.manual_seed(config["seed"])
    if not banks:
        poses = training_poses(
            corpus, np.load(root / "endpoint_partition.npy"), data["reserved_relations"], rng
        )
        np.save(out / "training_pose_goals.npy", poses)
        roots = np.arange(1, corpus.size)
        banks = [roots, roots]
    model = TokenEncoder(input_dim=corpus.input_dim, **config["model"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=opts["learning_rate"])
    states = torch.tensor(np.asarray(corpus.states), device=device)
    bits = torch.eye(corpus.n, device=device)
    children = torch.tensor(np.asarray(corpus.children), device=device)
    truth = torch.tensor(np.asarray(corpus.distances), device=device, dtype=torch.float32)
    origin = bits.flatten().unsqueeze(0)
    strata = []
    for bank in banks:
        depths = corpus.distances[bank]
        strata.append([bank[depths == d] for d in np.unique(depths) if d > 0])

    def draw(count, bank_index):
        # Cover the natural distribution and the short and long distance tails.
        layers = strata[bank_index]
        per_layer = count // (2 * len(layers))
        parts = [rng.choice(pool, per_layer) for pool in layers]
        parts.append(rng.choice(banks[bank_index], size=count - per_layer * len(parts)))
        return torch.as_tensor(np.concatenate(parts), device=device)

    def predict(ids):
        shape = ids.shape
        vectors = model.encode(bits[states[ids.reshape(-1)].long()].reshape(-1, corpus.input_dim))
        return model.distance(vectors, model.encode(origin)).reshape(shape)

    criterion = float("inf")
    validation = ["validation", "unseen_endpoint_validation", "unseen_both_validation"]
    for step in range(1, opts["steps"] + 1):
        model.train()
        pts = draw(opts["batch_size"], 0)
        kids = children[draw(opts["decision_batch_size"], 1)].long()
        point_loss = F.smooth_l1_loss(predict(pts), truth[pts])
        child_scores = predict(kids)
        rank_loss = soft_rank_loss(
            child_scores,
            truth[kids],
            torch.ones_like(kids, dtype=torch.bool),
            opts["rank_temperature"],
        )
        opt.zero_grad(set_to_none=True)
        (point_loss + opts["rank_weight"] * rank_loss).backward()
        opt.step()
        if step == 1 or step % opts["eval_every"] == 0 or step == opts["steps"]:
            scores = evaluate(model, corpus, data, config, cohorts=validation, planning=False)[
                "cohorts"
            ]
            score = np.mean(
                [v["finite_huber"] + v["candidate_soft_rank_loss"] for v in scores.values()]
            )
            row = dict(
                step=step,
                objective=float(score),
                metrics={
                    k: {
                        m: v[m]
                        for m in (
                            "finite_mae",
                            "shortest_action_rate",
                            "strict_candidate_order_accuracy",
                        )
                    }
                    for k, v in scores.items()
                },
            )
            with (out / "progress.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            if score < criterion:
                criterion = score
                atomic_save(
                    dict(
                        model_type="exact_state_pairs",
                        task="token_swapping",
                        scope=corpus.scope,
                        config=config,
                        step=step,
                        input_dim=corpus.input_dim,
                        source_commit=commit,
                        model=model.state_dict(),
                    ),
                    out / "best.pt",
                )
    chosen = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(chosen["model"])
    model.eval()
    fixed = ["protected_relation_test", "fresh_unseen_endpoint_test", "fresh_unseen_both_test"]
    metrics = evaluate(model, corpus, data, config, cohorts=fixed)["cohorts"]
    with torch.no_grad():
        scores = np.concatenate(
            [
                predict(ids).cpu().numpy()
                for ids in torch.arange(corpus.size, device=device).split(8192)
            ]
        )
    graph = full_policy(scores, corpus.children, corpus.distances, config["evaluation"]["horizon"])
    atomic_json(
        out / "summary.json",
        dict(step=chosen["step"], last_step=step, cohorts=metrics, full_graph=graph),
    )
    corpus.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    train(read_config(args.config), args.out, args.source_commit, args.device)
