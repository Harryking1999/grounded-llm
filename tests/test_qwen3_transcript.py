from grounded_llm.core.sft.text import chat_ids
from grounded_llm.core.sft.transcript import encode_trajectory
from grounded_llm.core.sft.types import Demonstration, SupervisedTurn


class Qwen3TemplateFixture:
    """Model the native template's empty thinking block at the active turn."""

    grounded_chat_template = {"enable_thinking": False}
    map_token_suffix = "<map-start><map-end>"

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert enable_thinking is False
        chunks = []
        for index, message in enumerate(messages):
            chunks.append(f"<|im_start|>{message['role']}\n")
            if message["role"] == "assistant" and index == len(messages) - 1:
                chunks.append("<think>\n\n</think>\n\n")
            chunks.append(message["content"] + "<|im_end|>\n")
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        rendered = "".join(chunks)
        return self.encode(rendered, add_special_tokens=False) if tokenize else rendered


def test_qwen3_rendering_keeps_training_and_generation_prefixes_aligned():
    tokenizer = Qwen3TemplateFixture()
    answers = ("Reason: A.\n<action>2</action>", "Reason: B.\n<done/>")
    turns = (
        SupervisedTurn("start", answers[0], None, (), 2),
        SupervisedTurn("goal", answers[1], None, (), None),
    )
    demo = Demonstration(turns, (), True)
    legacy = encode_trajectory(demo, tokenizer, 4096)
    tokenizer.grounded_chat_template = {
        "enable_thinking": False,
        "strip_empty_thinking": True,
    }
    fixed = encode_trajectory(demo, tokenizer, 4096)
    assert fixed.answer_tokens == legacy.answer_tokens
    assert [label for label in fixed.labels if label != -100] == [
        label for label in legacy.labels if label != -100
    ]
    messages = []
    for index, turn in enumerate(turns):
        messages.append({"role": "user", "content": turn.user_text})
        prompt = chat_ids(tokenizer, messages, add_generation_prompt=True)
        assert prompt == fixed.input_ids[:len(prompt)]
        target = [label for label, snapshot in zip(fixed.labels, fixed.token_map_ids, strict=True)
                  if label != -100 and snapshot == index]
        assert "".join(map(chr, target)) == turn.answer_text + "<|im_end|>\n"
        assert fixed.labels[len(prompt):len(prompt) + len(target)] == target
        messages.append({"role": "assistant", "content": turn.answer_text})
