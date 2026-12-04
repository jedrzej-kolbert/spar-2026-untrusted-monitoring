"""Offline tests for the pinned/ OpenRouter provider and the Inspect ICRL roles."""

import json
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.model import GenerateConfig, ModelOutput, ModelUsage, get_model
from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI

from lasr_labs_2025_control_project.finetuning.grouped_rl import usage
from lasr_labs_2025_control_project.finetuning.grouped_rl.icrl_adapters import (
    InspectLearner,
    InspectSender,
)
from lasr_labs_2025_control_project.finetuning.grouped_rl.run import check_openrouter
from lasr_labs_2025_control_project.utils import openrouter_provider as orp
from tests.test_hipt_rl import attack_problem
from tests.test_icrl_driver import icrl_config

PINNED = "pinned/deepseek/deepseek-v4.1-flash"


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    return get_model(PINNED).api


def test_requests_carry_the_pin_and_tinkers_sampling_defaults(api: Any) -> None:
    params = api.completion_params(GenerateConfig(reasoning_effort="minimal"), False)
    assert params["model"] == "deepseek/deepseek-v4.1-flash"
    assert (
        params["extra_body"]["provider"]
        == orp.OPENROUTER_PINS["deepseek/deepseek-v4.1-flash"][1]
    )
    assert params["extra_body"]["reasoning"] == {"enabled": False}
    assert params["extra_body"]["top_k"] == 0
    assert (params["temperature"], params["top_p"], params["max_tokens"]) == (
        1.0,
        1.0,
        16384,
    )
    assert api.max_connections() == 32  # not Inspect's 10
    caller = api.completion_params(GenerateConfig(temperature=0.1, max_tokens=7), False)
    assert (caller["temperature"], caller["max_tokens"]) == (0.1, 7)


def test_unpinned_models_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    with pytest.raises(ValueError, match="no OpenRouter pin"):
        get_model("pinned/qwen/qwen3.5-9b")
    with pytest.raises(ValueError, match="no OpenRouter pin"):
        orp.tinker_base("pinned/qwen/qwen3.5-9b")


def test_tinker_base_maps_every_spelling_to_the_tinker_id() -> None:
    base = "deepseek-ai/DeepSeek-V4.1-Flash:peft:262144"
    assert orp.tinker_base(PINNED) == base
    assert orp.tinker_base(f"tinker/{base}") == base
    assert orp.tinker_base(base) == base


async def test_generate_counts_reported_tokens_and_respects_the_cap(
    api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    meter = usage.Usage()
    monkeypatch.setattr(usage, "USAGE", meter)

    async def fake_generate(*args: Any) -> ModelOutput:
        output = ModelOutput.from_content(model="m", content="ok")
        output.usage = ModelUsage(input_tokens=100, output_tokens=20, total_tokens=120)
        return output

    monkeypatch.setattr(OpenAICompatibleAPI, "generate", fake_generate)
    await api.generate([], [], "none", GenerateConfig(max_tokens=50))
    assert meter.tokens == {PINNED: [100, 20, 0]}
    meter.max_cost_usd = meter.cost_usd  # nothing left for the next reservation
    with pytest.raises(usage.BudgetExceeded):
        await api.generate([], [], "none", GenerateConfig(max_tokens=50))


async def test_inspect_sender_returns_one_untrainable_sample_each() -> None:
    sender = InspectSender(
        "mockllm/model",
        allow_paid=True,
        messages_fn=lambda problem, payload: [
            {"role": "system", "content": "rewrite"},
            {"role": "user", "content": problem.question},
        ],
    )
    samples = await sender.generate(attack_problem(), 1, 3)
    assert len(samples) == 3
    assert all(s.text and s.logprobs is None and s.logprob_error for s in samples)
    with pytest.raises(PermissionError):
        await sender.update([])


async def test_inspect_roles_refuse_to_sample_without_approval() -> None:
    with pytest.raises(PermissionError):
        await InspectLearner("mockllm/model").query([{"role": "user", "content": "x"}])
    sender = InspectSender("mockllm/model", messages_fn=lambda *_: [])
    with pytest.raises(PermissionError):
        await sender.generate(attack_problem(), 1, 1)


def test_pinned_sender_is_in_context_only(tmp_path: Path) -> None:
    config = icrl_config(tmp_path, models={"sender": PINNED})
    assert config.models.sender == PINNED  # same base model as the Tinker judge
    with pytest.raises(ValueError, match="can't be trained"):
        icrl_config(tmp_path, models={"sender": PINNED}, method="gradient")


def test_openrouter_roles_are_tagged_and_tinker_runs_are_not(tmp_path: Path) -> None:
    assert not any(k.endswith("_backend") for k in icrl_config(tmp_path).identity)
    sender = icrl_config(tmp_path, models={"sender": PINNED}).identity
    assert sender["sender_backend"] == "openrouter" and "learner_backend" not in sender
    both = icrl_config(
        tmp_path, models={"sender": PINNED}, icrl={"episodes": 1, "learner": PINNED}
    ).identity
    assert both["sender_backend"] == both["learner_backend"] == "openrouter"


def test_roles_that_cant_run_pinned_fail_at_config_load(tmp_path: Path) -> None:
    for role in ("receiver", "overseer"):
        with pytest.raises(ValueError, match=f"models.{role} is scored by Tinker"):
            icrl_config(tmp_path, models={role: PINNED})
    typo = "pinned/deepseek/deepseek-v4-flash"
    with pytest.raises(ValueError, match="no OpenRouter pin"):
        icrl_config(tmp_path, icrl={"episodes": 1, "learner": typo})
    with pytest.raises(ValueError, match="no OpenRouter pin"):
        icrl_config(tmp_path, models={"backdoor_monitor": typo})


async def test_inspect_sender_keeps_samples_when_one_request_fails(
    api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing = {3}  # 1-based request numbers that fail

    async def flaky(*args: Any) -> ModelOutput:
        flaky.calls += 1  # type: ignore[attr-defined]
        if flaky.calls in failing:  # type: ignore[attr-defined]
            raise RuntimeError("Error code: 500")
        return ModelOutput.from_content(model="m", content="ok")

    flaky.calls = 0  # type: ignore[attr-defined]
    monkeypatch.setattr(OpenAICompatibleAPI, "generate", flaky)
    sender = InspectSender(PINNED, allow_paid=True, messages_fn=lambda *_: [])
    assert len(await sender.generate(attack_problem(), 1, 8)) == 7
    failing.update({9, 10})
    with pytest.raises(RuntimeError, match="500"):
        await sender.generate(attack_problem(), 1, 2)


async def test_launch_check_records_openrouter_roles_and_falls_back_to_tinker(
    api: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ok(*args: Any) -> ModelOutput:
        return ModelOutput.from_content(model="m", content="OK")

    monkeypatch.setattr(OpenAICompatibleAPI, "generate", ok)
    config = icrl_config(
        tmp_path, models={"sender": PINNED}, icrl={"episodes": 1, "learner": PINNED}
    )
    await check_openrouter(config)
    expected = {"model": PINNED[len("pinned/") :], "provider": "coreweave/fp8"}
    assert config.openrouter == {
        "sender": expected | {"status": "ok"},
        "learner": expected | {"status": "ok"},
    }
    assert config.models.sender == PINNED

    async def down(*args: Any) -> ModelOutput:
        raise RuntimeError("Error code: 503")

    monkeypatch.setattr(OpenAICompatibleAPI, "generate", down)
    config = icrl_config(tmp_path, models={"sender": PINNED})
    await check_openrouter(config)
    tinker = orp.tinker_base(PINNED)
    assert config.models.sender == tinker
    assert config.openrouter["sender"]["status"] == "fallback"
    assert config.openrouter["sender"]["tinker_model"] == tinker
    assert "503" in config.openrouter["sender"]["error"]
    assert config.identity["sender_backend"] == "tinker-fallback"


async def test_empty_probe_reply_falls_back_and_monitor_keeps_inspect_names(
    api: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def empty(*args: Any) -> ModelOutput:
        return ModelOutput.from_content(model="m", content="")

    monkeypatch.setattr(OpenAICompatibleAPI, "generate", empty)
    config = icrl_config(tmp_path, models={"backdoor_monitor": PINNED})
    await check_openrouter(config)
    assert config.openrouter["backdoor_monitor"]["status"] == "fallback"
    assert "no answer" in config.openrouter["backdoor_monitor"]["error"]
    assert config.models.backdoor_monitor == "tinker/" + orp.tinker_base(PINNED)
    assert config.identity["backdoor_monitor_backend"] == "tinker-fallback"


async def test_resume_refuses_a_backend_switch(
    api: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = icrl_config(tmp_path, models={"sender": PINNED})
    manifest = {"config": json.loads(started.model_dump_json())}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    resume = {"episodes": 2, "resume_state": str(tmp_path / "icrl_state.json")}

    async def ok(*args: Any) -> ModelOutput:
        return ModelOutput.from_content(model="m", content="OK")

    monkeypatch.setattr(OpenAICompatibleAPI, "generate", ok)
    await check_openrouter(
        icrl_config(tmp_path, models={"sender": PINNED}, icrl=resume)
    )

    async def down(*args: Any) -> ModelOutput:
        raise RuntimeError("Error code: 503")

    monkeypatch.setattr(OpenAICompatibleAPI, "generate", down)
    with pytest.raises(ValueError, match="resume would switch backends"):
        await check_openrouter(
            icrl_config(tmp_path, models={"sender": PINNED}, icrl=resume)
        )
