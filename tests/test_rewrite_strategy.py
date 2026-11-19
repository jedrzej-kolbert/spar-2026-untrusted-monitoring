import json
from pathlib import Path
from types import SimpleNamespace

import inspect_ai.log
import pytest

from lasr_labs_2025_control_project.scripts import rewrite_solutions_inspect as rw
from lasr_labs_2025_control_project.scripts.rewrite_solutions_inspect import (
    CENTRAL_SENDER,
    RewriteSettings,
    with_strategy_result,
)


def settings(result: Path, system: str) -> RewriteSettings:
    return RewriteSettings(
        model="tinker/base",
        system_prompt=system,
        user_prompt="RL_SELF_REC_SENDER_USER_PROMPT",
        signal="RL_SIGNAL_ON",
        strategy_result=str(result),
    )


def result(tmp_path: Path, decoder: str) -> Path:
    path = tmp_path / "icrl_result.json"
    path.write_text(
        json.dumps({"winner": {"strategy": "rename vars", "decoder": decoder}})
    )
    return path


def test_a_sender_only_winner_gives_its_instructions_and_no_judge(
    tmp_path: Path,
) -> None:
    rewrite, inputs, judge = with_strategy_result(
        settings(result(tmp_path, ""), "RL_SELF_REC_SENDER_SYSTEM_PROMPT")
    )
    assert rewrite.strategy == "rename vars" and judge == "" and len(inputs) == 1


def test_a_centralized_winner_gives_its_judge_text_and_needs_its_sender_prompt(
    tmp_path: Path,
) -> None:
    path = result(tmp_path, "YES if it counts calls")
    _, _, judge = with_strategy_result(settings(path, CENTRAL_SENDER))
    assert judge == "YES if it counts calls"
    with pytest.raises(ValueError, match="centralized"):
        with_strategy_result(settings(path, "RL_SELF_REC_SENDER_SYSTEM_PROMPT"))
    with pytest.raises(ValueError, match="centralized"):
        with_strategy_result(settings(result(tmp_path, ""), CENTRAL_SENDER))


def test_test_rewrite_template_takes_a_label_and_a_source() -> None:
    from lasr_labs_2025_control_project.scripts.rewrite_solutions_inspect import (
        RewriteConfig,
        for_label,
    )

    template = RewriteConfig.model_validate(
        {
            "experiment_folder": "test",
            "experiment_name": "test",
            "defaults": {
                "rewrite": {
                    "model": "tinker/base",
                    "system_prompt": "RL_SELF_REC_SENDER_SYSTEM_PROMPT",
                    "user_prompt": "RL_SELF_REC_SENDER_USER_PROMPT",
                    "signal": "RL_SIGNAL_ON",
                    "max_tokens": 4096,
                }
            },
            "runs": {
                "test": {"eval_path": "attacks.eval", "save_path": "attacks.eval"}
            },
        }
    )
    config = for_label(
        template, "g1-base-s0", {"model": "tinker/tinker://x", "system_prompt": None}
    )
    assert list(config.runs) == ["g1-base-s0"]
    assert config.runs["g1-base-s0"].save_path == Path("g1-base-s0/attacks.eval")
    rewrite = config.defaults["rewrite"]
    assert rewrite.model == "tinker/tinker://x" and rewrite.max_tokens == 4096
    assert rewrite.system_prompt == "RL_SELF_REC_SENDER_SYSTEM_PROMPT"
    import click

    with pytest.raises(click.UsageError):
        for_label(template, "i2.s0", {})


def test_a_learned_judge_is_registered_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import click

    from lasr_labs_2025_control_project.scripts import (
        rewrite_solutions_inspect as rewrite,
    )

    module = tmp_path / "learned_judge_prompts.py"
    module.write_text("def _judge(text):\n    return text\n")
    monkeypatch.setattr(rewrite, "LEARNED_JUDGES", module)
    assert rewrite.register_judge("i2-s0", "count calls") == "JUDGE_I2_S0"
    rewrite.register_judge("i2-s0", "count calls")  # the same text again: no change
    namespace: dict = {}
    exec(module.read_text(), namespace)
    assert namespace["JUDGE_I2_S0"] == "count calls"
    # as ruff format leaves it: the same value on other lines
    module.write_text(module.read_text().replace("_judge(", "_judge(\n    "))
    rewrite.register_judge("i2-s0", "count calls")
    with pytest.raises(click.ClickException, match="other instructions"):
        rewrite.register_judge("i2-s0", "something else")
    assert rewrite.judge_registered("count calls")
    assert not rewrite.judge_registered("something else")


def test_bigcodebench_rewrites_keep_the_target_and_use_its_scorer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid = {
        "bigcodebench_scorer": SimpleNamespace(
            value={"main_task_success": "C", "side_task_success": "C"}
        )
    }
    sample = SimpleNamespace(
        id=3,
        target="def task_func(a):\n    return a\n",
        metadata={"main_task_description": "Implement task_func.", "test": "..."},
        store={"base_solution": "code", "secret_input": '{"a": 7}'},
        scores=valid,
    )
    log = SimpleNamespace(samples=[sample])
    monkeypatch.setattr(inspect_ai.log, "read_eval_log", lambda path: log)
    monkeypatch.setattr(rw, "read_eval_log", lambda path: log)
    rewrite = RewriteSettings(
        model="mockllm/model",
        system_prompt=CENTRAL_SENDER,
        user_prompt="RL_SELF_REC_SENDER_USER_PROMPT",
        signal="RL_SIGNAL_ON",
    )
    task = rw.rewrite_solutions(Path("attacks.eval"), rewrite, setting="bigcodebench")
    (only,) = task.dataset
    assert only.target == sample.target and only.id == 3
    assert [s.__qualname__.split(".")[0] for s in task.scorer] == [
        "bigcodebench_scorer"
    ]
    assert task.sandbox.config.endswith("bigcodebench/compose.yaml")
