"""Train the frozen Exercise-Random recipe and evaluate the selected checkpoint."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import subprocess
import sys

from grounded_llm.artifacts import read_json
from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from .training_scope import stage_config


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def launch(args, module, action, fields, log, *, distributed=False):
    command = [sys.executable, "-u"]
    if distributed:
        command.extend(["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1"])
    command.extend(["-m", f"experiments.map_encoder_sft.src.{module}", action, "--model-path", args.model])
    with log.open("a", encoding="utf-8") as stream:
        subprocess.run(command + list(map(str, fields)), stdout=stream, stderr=subprocess.STDOUT, check=True)


def train(args, module, stage, endpoint, fields, *, segmented=False):
    directory = args.out / f"train{stage}"
    checkpoint = directory / f"checkpoint-{endpoint}"
    if (checkpoint / "evaluation_ready.json").is_file():
        return checkpoint
    resume = sorted((p for p in directory.glob("checkpoint-*") if (p / "resume.pt").is_file()
                     and (p / "evaluation_ready.json").is_file()), key=lambda p: int(p.name.split("-")[-1]))
    if resume:
        fields += ["--resume", resume[-1]]
    if segmented:
        fields += ["--smoke-steps", endpoint]
    launch(args, module, "train", ["--out", directory, "--config", args.out / f"stage{stage}.json", *fields],
           args.out / f"train{stage}.log", distributed=True)
    expected = "smoke_completed" if segmented else "completed"
    if read_json(directory / "finished.json") != dict(status=expected, step=endpoint):
        raise ValueError(f"Unexpected finish for stage {stage}")
    if not (checkpoint / "evaluation_ready.json").is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def prepare_run(args, config):
    ready = read_json(args.data / "ready.json")
    matrix, _ = config["training_scope"].split("#")
    scope = read_config(config["training_scope"])
    if (ready["name"] != config["name"] or ready["physical_training_inputs"] or
            ready["config_sha256"] != digest(args.config) or ready["exposures"] != scope["exposures"]):
        raise ValueError("Prepared data belongs to another recipe")
    data = args.data / "dense"
    if ready["stage1_split_sha256"] != digest(data / "stage1/split.json"):
        raise ValueError("Stage 1 split changed after publication")
    args.out.mkdir(parents=True, exist_ok=True)
    for stage in (1, 2, 3):
        conf = stage_config(matrix, scope, stage, 1, args.out)
        conf["model"] = config["model"]
        conf["data"]["arrival_source"] = str(args.data / "base/stage1" if stage == 2 else data / "stage1")
        if stage == 2:
            conf["data"]["training_indices"] = str(data / "ranking.npy")
        path = args.out / f"stage{stage}.json"
        if path.is_file():
            if conf != read_json(path):
                raise ValueError(f"Stage {stage} config changed after expansion")
        else:
            atomic_json(path, conf)
    return data


def record(args, phase, **fields):
    import os

    atomic_json(args.out / "pipeline.json", dict(phase=phase, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), **fields))


def rollout(args, checkpoint, data, directory, count, test):
    if not (directory / "metrics.json").is_file():
        launch(args, "execution_sft", "rollout", ["--checkpoint", checkpoint, "--data", data,
               "--out", directory, "--control-rule", test["control_rule"], "--action-budget", test["action_budget"]],
               directory.with_suffix(".log"))
    actual = read_json(directory / "metrics.json")["all"]
    if actual["tasks"] != count:
        raise ValueError(f"Expected {count} fixed queries in {directory}")
    return actual


def fit(args, config, data):
    first = args.out / "train1/checkpoint-562900"
    if not (first / "evaluation_ready.json").is_file():
        raise FileNotFoundError(first)
    record(args, "stage2", parent=str(first))
    second = train(args, "sequence_ranking", 2, 535280,
                   ["--data", data / "stage2", "--initialize-from", first])
    stage3 = read_json(args.out / "stage3.json")
    if Path(stage3["baselines"]["execution"]["initialize_from"]) != second:
        raise ValueError("Unexpected Stage 2 checkpoint")
    scores = []
    for epoch in range(1, stage3["training"]["epochs"] + 1):
        record(args, "stage3", epoch=epoch, parent=str(second))
        checkpoint = train(args, "execution_sft", 3, epoch * 12500, ["--data", data / "stage3"], segmented=True)
        record(args, "stage3_dev", epoch=epoch, checkpoint=str(checkpoint))
        score = rollout(args, checkpoint, data / "rollout_dev", args.out / f"dev_epoch_{epoch}",
                        config["generation"]["rollout_cases"], config["test"])
        scores.append(dict(epoch=epoch, checkpoint=str(checkpoint), **score))
        best = max(scores, key=lambda score: score["completion"])
        atomic_json(args.out / "selection.json", dict(best=best, epochs=scores, selection_data="synthetic_dev"))
        if epoch - best["epoch"] >= 2:
            break
    record(args, "fit_complete", selected=best["checkpoint"])


def check_suite(directory, config):
    release = read_json(directory / "evaluation_ready.json")
    rows = read_json(directory / "evaluation.json")
    if (release["release"] != config["test"]["map_release"] or len(rows) != 1375 or
            len({row["task"] for row in rows}) != 8):
        raise ValueError("Fixed V3 1,375-question suite required")
    return rows


def greedy(directory, args, config):
    import torch
    from .text_tool_protocol import BUDGET, SEED, Episode

    rows = check_suite(directory, config)
    if config["test"]["action_budget"] != BUDGET:
        raise ValueError("Action budget differs from the established greedy reference")
    registry = read_json(directory / "registry.json")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    counts = defaultdict(Counter)
    cases = []
    with torch.inference_mode():
        for row in rows:
            episode = Episode(row)
            while episode.observe("rank", registry) is not None:
                episode.respond(str(episode.best[0]), 0)
            result = episode.result()
            cases.append({k: result[k] for k in ("case", "task", "reason", "arrived")})
            for group in ("all", row["task"]):
                counts[group].update(tasks=1, arrival=int(result["arrived"]))
    atomic_json(args.out / "cases.json", cases)
    atomic_json(args.out / "metrics.json", dict(counts))
    atomic_json(args.out / "protocol.json", dict(seed=SEED, budget=BUDGET, policy="first_map_ranked_legal_id",
                suite_sha256=digest(directory / "evaluation.json"), release=config["test"]["map_release"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("stage1", "fit", "test", "greedy"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--fixed-test", type=Path)
    args = parser.parse_args()
    config = read_json(args.config)
    if args.phase == "greedy":
        greedy(args.fixed_test, args, config)
        return
    data = prepare_run(args, config)
    if args.phase == "stage1":
        record(args, "stage1")
        first = train(args, "three_stage", 1, 562900, ["--stage", "abstraction", "--data", data / "stage1",
                      "--split", data / "stage1/split.json"])
        record(args, "stage1_complete", checkpoint=str(first))
    elif args.phase == "fit":
        fit(args, config, data)
    else:
        status = read_json(args.out / "pipeline.json")
        if status["phase"] not in {"fit_complete", "completed"}:
            raise ValueError("Fixed real test is reachable only after synthetic selection finishes")
        rows = check_suite(args.fixed_test, config)
        score = rollout(args, status["selected"], args.fixed_test, args.out / "fixed_v3_test", len(rows), config["test"])
        record(args, "completed", selected=status["selected"], fixed_v3_test=score)


if __name__ == "__main__":
    main()
