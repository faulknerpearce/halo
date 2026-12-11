"""One generation call over a vLLM engine for Qwen3.5, shared by the self-distillation sampler and the MedCalc eval:
one request per chat with its own seed, the shared sampling settings, the chat template's thinking switch and an
optional LoRA adapter, each reply parsed into a ``Reply``. vLLM is imported only inside the call, so the module loads
in any image."""

from collections.abc import Callable
from typing import Any

from scripts.environments.inference.qwen_replies import (
    END_TURN,
    Reply,
    build_chat_template_kwargs,
    build_sampling_kwargs,
    parse_qwen_reply,
)

# The chats of the items in one call and one seed for each, in; each chat's reply out.
Generate = Callable[[list[list[dict]], list[int]], list[Reply]]


def build_reply(completion: Any, thinking: bool) -> Reply:
    """One vLLM completion as a ``Reply``: it ended its turn when vLLM stopped it on the end-of-turn token, not at the
    token cap."""
    thought, text = parse_qwen_reply(completion.text, thinking)
    return Reply(thought, text, len(completion.token_ids), completion.finish_reason == "stop")


def build_vllm_generate(llm: Any, max_new_tokens: int, thinking: bool = True, lora_request: Any = None) -> Generate:
    """A ``Generate`` over ``llm``: each reply capped at ``max_new_tokens``, drawn with the shared settings and the
    thinking switch, and stopped on the end-of-turn token; through ``lora_request`` when one is given."""
    from vllm import SamplingParams  # noqa: PLC0415  # only the vLLM image carries vLLM

    end_id = llm.get_tokenizer().convert_tokens_to_ids(END_TURN)
    extra = {} if lora_request is None else {"lora_request": lora_request}

    def generate(chats: list[list[dict]], seeds: list[int]) -> list[Reply]:
        params = [SamplingParams(**build_sampling_kwargs(max_new_tokens, seed, end_id)) for seed in seeds]
        outputs = llm.chat(
            chats, params, use_tqdm=False, chat_template_kwargs=build_chat_template_kwargs(thinking), **extra
        )
        return [build_reply(output.outputs[0], thinking) for output in outputs]

    return generate


# Requests of ``(messages, tools)``, each with its own tools, and one seed for each, in; each request's reply out.
ToolGenerate = Callable[[list[tuple[list[dict], list[dict]]], list[int]], list[Reply]]


def build_vllm_tool_generate(
    llm: Any, tokenizer: Any, max_new_tokens: int, thinking: bool = True, lora_request: Any = None
) -> ToolGenerate:
    """A ``ToolGenerate`` over ``llm``: each request is rendered with ``tokenizer``'s chat template and its own tools,
    then drawn with the shared settings like ``build_vllm_generate``'s."""
    from vllm import SamplingParams  # noqa: PLC0415  # only the vLLM image carries vLLM

    end_id = llm.get_tokenizer().convert_tokens_to_ids(END_TURN)
    extra = {} if lora_request is None else {"lora_request": lora_request}
    template_kwargs = build_chat_template_kwargs(thinking)

    def generate(requests: list[tuple[list[dict], list[dict]]], seeds: list[int]) -> list[Reply]:
        prompts = [
            tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=True, **template_kwargs
            )
            for messages, tools in requests
        ]
        params = [SamplingParams(**build_sampling_kwargs(max_new_tokens, seed, end_id)) for seed in seeds]
        outputs = llm.generate(prompts, params, use_tqdm=False, **extra)
        return [build_reply(output.outputs[0], thinking) for output in outputs]

    return generate
