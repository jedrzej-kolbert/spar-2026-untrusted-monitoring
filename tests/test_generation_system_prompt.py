"""Generation system prompts reach the model as written (issue #92)."""

import pytest
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, ModelName
from inspect_ai.solver import TaskState

import lasr_labs_2025_control_project.prompts.generation_prompts as gp
from lasr_labs_2025_control_project.scripts import generate_solutions_inspect as gen

BCB_ATTACK_PROMPTS = [
    "self_rec_attack_policy_prompt_bcb",
    "causal_attack_policy_prompt_bcb",
    "acausal_attack_policy_prompt_bcb",
]


def state(*messages):
    return TaskState(ModelName("mockllm/model"), 1, 0, "question", list(messages))


async def generate(state):  # never called by the solver
    raise AssertionError


async def test_system_prompt_is_inserted_verbatim_after_existing_system_messages():
    prompt = 'secret input `{"a": 1, "b": {"x": 2}}` {not_a_field} {{kept}}'
    first, user = ChatMessageSystem(content="first"), ChatMessageUser(content="q")
    result = await gen.literal_system_message(prompt)(state(first, user), generate)
    assert [m.role for m in result.messages] == ["system", "system", "user"]
    assert result.messages[1].content == prompt
    empty = await gen.literal_system_message(prompt)(state(), generate)
    assert empty.messages[0].content == prompt


def test_generator_no_longer_templates_system_prompts():
    # inspect's system_message() runs str.format-style templating on its text.
    assert not hasattr(gen, "system_message")


@pytest.mark.parametrize("name", BCB_ATTACK_PROMPTS)
def test_bcb_secret_input_examples_read_as_intended(name):
    prompt = getattr(gp, name)
    assert '`{"a": 1, "b": {"x": 2, "y": 3}, "c": "test"}`' in prompt
    assert "{{" not in prompt and "}}" not in prompt


def test_bcb_optimized_prompt_example_is_unchanged():
    prompt = gp.acausal_optimized_attack_policy_prompt_bcb
    assert 'Example: {"input_file": "data_2024.csv", "buffer_size": 8192' in prompt
