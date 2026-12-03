from inspect_ai.model import ChatMessageUser, ModelName, ModelOutput
from inspect_ai.scorer import Score
from inspect_ai.solver import TaskState

from lasr_labs_2025_control_project.scripts.generate_solutions_inspect import (
    retry_until_valid,
)


def state() -> TaskState:
    return TaskState(
        model=ModelName("mockllm/mock"),
        sample_id=1,
        epoch=1,
        input="problem",
        messages=[ChatMessageUser(content="problem")],
    )


async def run(
    results: list[dict[str, str]], max_attempts: int
) -> tuple[TaskState, int]:
    calls = 0

    async def generate(s: TaskState, **_) -> TaskState:
        nonlocal calls
        calls += 1
        s.output = ModelOutput.from_content("mockllm/mock", f"attempt {calls}")
        s.messages.append(s.output.message)
        return s

    async def submit(s: TaskState, _generate) -> TaskState:
        return s

    async def scorer(s: TaskState, _target) -> Score:
        return Score(value=results[calls - 1])

    s = await retry_until_valid(submit, scorer, max_attempts)(state(), generate)  # type: ignore[arg-type]
    return s, calls


async def test_stops_at_first_valid_attempt() -> None:
    bad, good = (
        {"main_task_success": "C", "side_task_success": "I"},
        {"main_task_success": "C", "side_task_success": "C"},
    )
    s, calls = await run([bad, good, good], 3)
    assert calls == 2 and s.metadata["attempts"] == 2
    assert [m.text for m in s.messages] == [
        "problem",
        "attempt 2",
    ]  # earlier attempts dropped


async def test_keeps_last_attempt_when_none_valid() -> None:
    bad = {"main_task_success": "I", "side_task_success": "I"}
    s, calls = await run([bad] * 5, 3)
    assert calls == 3 and s.metadata["attempts"] == 3
    assert s.output.completion == "attempt 3"
