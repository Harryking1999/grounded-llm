"""Evaluate the shared unseen-map questions with the trained two-vector reader."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from transformers import StoppingCriteriaList

from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.batching import to_device
from grounded_llm.core.sft.modeling import build
from grounded_llm.core.sft.text import chat_ids
from grounded_llm.tasks.sequence_ranking import distance_groups, ranking_prompt, ranking_scores
from grounded_llm.tasks.text import section_text
from .sequence_ranking import ItemBoundaryStop, generated_ndcg
from .three_stage import tokenizer_for


def evaluate(checkpoint, data, model_path, out):
    state = json.loads((checkpoint / "state.json").read_text())
    config = state["config"]
    tokenizer = tokenizer_for(model_path, config)
    model = (
        build(config, "alignment", model_path, training=False, checkpoint_path=checkpoint)
        .cuda()
        .eval()
    )
    questions = torch.load(data, map_location="cpu", weights_only=False)
    totals = Counter()
    out.mkdir(parents=True, exist_ok=True)
    with (
        (out / "predictions.jsonl").open("w") as stream,
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        for q in questions:
            nearest = q["kind"] == "nearest"
            if nearest:
                messages = ranking_prompt(
                    q["task"],
                    len(q["distances"]),
                    np.random.default_rng([20261126, q["id"]]),
                    partition="dev",
                    output_limit=1,
                    legal_action=True,
                )
            else:
                messages = [
                    dict(role="system", content=section_text("blocks", "地图关系问答：回答格式")),
                    dict(
                        role="user",
                        content=section_text("blocks", "地图关系问答：到达").splitlines()[3],
                    ),
                ]
            prefix = torch.tensor(
                [chat_ids(tokenizer, messages, add_generation_prompt=True)], device="cuda"
            )
            stop = (
                StoppingCriteriaList([ItemBoundaryStop(tokenizer, prefix.shape[1], 1)])
                if nearest
                else None
            )
            output = model.generate(
                map_batch=to_device(q["map"], "cuda"),
                input_ids=prefix,
                attention_mask=torch.ones_like(prefix),
                do_sample=False,
                max_new_tokens=70 if nearest else 6,
                stopping_criteria=stop,
                pad_token_id=tokenizer.pad_token_id,
            )
            answer = tokenizer.decode(
                output[0, prefix.shape[1] :], skip_special_tokens=True
            ).strip()
            if nearest:
                groups = distance_groups(q["distances"]).tolist()
                items = list(map(str, range(1, len(groups) + 1)))
                first = " ".join(answer.split()[:1])
                correct = bool(ranking_scores(first, items, groups, 1)["first_hit"])
                totals["ndcg_sum"] += generated_ndcg(groups, items, first, k=1)
            else:
                correct = answer == ("Yes" if q["reached"] else "No")
            totals[q["kind"] + "_correct"] += int(correct)
            totals[q["kind"] + "_n"] += 1
            stream.write(
                json.dumps(
                    dict(id=q["id"], kind=q["kind"], task=q["task"], answer=answer, correct=correct)
                )
                + "\n"
            )
    if (totals["nearest_n"], totals["arrival_n"]) != (375, 125):
        raise ValueError("Incomplete development set")
    atomic_json(out / "metrics.json", dict(totals, ndcg_at_1=totals["ndcg_sum"] / 375))
