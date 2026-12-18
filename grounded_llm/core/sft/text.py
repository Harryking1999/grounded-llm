"""Task-independent English wording for both map-reader studies."""

from collections.abc import Mapping


_QWEN3_ASSISTANT_HEADER = "<|im_start|>assistant\n"
_QWEN3_EMPTY_THINKING = "<think>\n\n</think>\n\n"


def chat_ids(tokenizer, messages, *, add_generation_prompt, **kwargs) -> list[int]:
    """Return token IDs across Transformers chat-template return formats."""
    if getattr(tokenizer, 'map_token_suffix', None):
        messages = [dict(m, content=m['content'] + tokenizer.map_token_suffix) if m['role'] == 'user' else m
                    for m in messages]
    options = {**getattr(tokenizer, 'grounded_chat_template', {}), **kwargs}
    strip_empty_thinking = options.pop('strip_empty_thinking', False)
    if strip_empty_thinking:
        if options.get('enable_thinking') is not False:
            raise ValueError("Stripping Qwen3's empty thinking block requires enable_thinking=False")
        rendered = tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=add_generation_prompt, **options)
        if add_generation_prompt or messages[-1]['role'] == 'assistant':
            # Qwen3 omits this block when an assistant turn becomes history.
            # Omit it at the active boundary too, so training and decoding see
            # the same prefix for every answer, including the terminal answer.
            history, header, answer = rendered.rpartition(_QWEN3_ASSISTANT_HEADER)
            if not header or not answer.startswith(_QWEN3_EMPTY_THINKING):
                raise ValueError("The active Qwen3 assistant turn has no empty thinking block")
            rendered = history + header + answer.removeprefix(_QWEN3_EMPTY_THINKING)
        encoded = tokenizer.encode(rendered, add_special_tokens=False)
    else:
        encoded = tokenizer.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=add_generation_prompt, **options)
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if not isinstance(encoded, list) or any(not isinstance(token, int) for token in encoded):
        raise TypeError("chat template must return one sequence of token IDs")
    return encoded


def task_opening(task_description: str) -> str:
    return (f"{task_description}\n"
            "Reaching the goal is the first priority; among valid solutions, prefer fewer moves.")


def terminal_text(state_description: str, actions: str, move_count: int,
                  move_name: str) -> str:
    return "\n".join((
        f"The current {state_description} matches the goal.",
        f"Executed actions: {actions}.",
        f"Summary: Reached the goal after {move_count} executed {move_name}.",
        "<done/>",
    ))
