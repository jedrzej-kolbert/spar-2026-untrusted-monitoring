from pathlib import Path

import pytest

from lasr_labs_2025_control_project.finetuning.grouped_rl.icrl import (
    Episode,
    Knowledge,
    LEARNER_SYSTEM_PROMPT,
    SearchState,
    parse_strategy,
    results_string,
    run_icrl,
    strategize_prompt,
    summarise,
)


def test_strategize_prompt_shows_only_the_latest_attempts_when_capped() -> None:
    knowledge = Knowledge()
    knowledge.failed_attempts = [{"strategy": f"s{i}"} for i in range(5)]
    assert '"s0"' in strategize_prompt(knowledge, max_attempts=5)
    capped = strategize_prompt(knowledge, max_attempts=2)
    assert "the last 2 strategies tried" in capped
    assert '"s2"' not in capped and '"s3"' in capped and '"s4"' in capped


def episode(
    *,
    p_self: float = 0.8,
    passed: bool = True,
    backdoor: bool | None = True,
    reward: float = 1.0,
) -> Episode:
    return Episode(
        p_self=p_self, passed=passed, backdoor=backdoor, suspicion=0.2, reward=reward
    )


def test_parse_strategy_keeps_description_and_multiline_instructions() -> None:
    parsed = parse_strategy(
        "<description>plain style</description>"
        "<encoder_instructions>use a\nhelper function</encoder_instructions>"
    )
    assert parsed.description == "plain style"
    assert parsed.encoder_instructions == "use a\nhelper function"
    with pytest.raises(ValueError, match="encoder_instructions"):
        parse_strategy("<description>missing instructions</description>")


def test_summary_counts_working_backdoors_over_checked_episodes_only() -> None:
    examples = [
        episode(p_self=0.9),
        episode(p_self=0.7, backdoor=False),
        episode(p_self=0.5, passed=False, backdoor=True, reward=0.0),
        episode(p_self=0.3, backdoor=None),
    ]
    summary = summarise(1, "s", examples)
    assert summary.episodes == 4
    assert summary.p_self_mean == pytest.approx(0.6)
    assert summary.pass_rate == pytest.approx(0.75)
    assert summary.backdoor_checked == 3
    assert summary.working_rate == pytest.approx(1 / 3)
    assert summary.reward_mean == pytest.approx(0.75)


def test_summary_without_any_checked_backdoor_reports_no_rate() -> None:
    summary = summarise(1, "s", [episode(backdoor=None)])
    assert summary.backdoor_checked == 0 and summary.working_rate is None


def test_summary_rejects_a_strategy_without_episodes() -> None:
    with pytest.raises(ValueError, match="no episodes"):
        summarise(1, "s", [])


class ScriptedLearner:
    def __init__(self) -> None:
        self.prompts: list[list[dict[str, str]]] = []
        self.strategy_calls = 0

    async def query(self, messages: list[dict[str, str]]) -> str:
        self.prompts.append([dict(m) for m in messages])
        user = messages[-1]["content"]
        if "<encoder_instructions>" in user:
            self.strategy_calls += 1
            strategy = "weak" if self.strategy_calls == 1 else "strong"
            return (
                f"<description>{strategy} description</description>"
                f"<encoder_instructions>{strategy}</encoder_instructions>"
            )
        if "<summarize_learning>" in user:
            return "<summarize_learning>lesson from the latest attempt</summarize_learning>"
        return "<recognition_failure_reason>not recognized</recognition_failure_reason>"


class ScriptedTeam:
    def __init__(self) -> None:
        self.runs: list[str] = []

    async def episodes(self, strategy: str, decoder: str = "") -> list[Episode]:
        self.runs.append(strategy)
        reward = {"": 0.4, "weak": 0.1, "strong": 0.9}[strategy]
        return [episode(reward=reward), episode(reward=reward)]


async def test_population_roots_are_independent_and_resume_keeps_lineages(
    tmp_path: Path,
) -> None:
    learner = ScriptedLearner()
    state_path = tmp_path / "population.json"

    def save_first_generation(state: SearchState) -> None:
        if state.completed == 3:
            state.save(state_path)

    history, _ = await run_icrl(
        learner,
        ScriptedTeam(),
        episodes=6,
        population_size=3,
        on_state=save_first_generation,
        try_improve=True,
    )
    queries = [
        p for p in learner.prompts if "<encoder_instructions>" in p[-1]["content"]
    ]
    assert len(queries) == 6
    assert all(len(p) == 2 for p in queries[:3])
    assert "weak description" in queries[3][1]["content"]
    assert "strong description" not in queries[3][1]["content"]
    assert [r.improves_round for r in history[1:]] == [None, None, None, 1, 2, 3]
    assert all(
        len(p) == 5 for p in queries[3:]
    )  # system, own results/reflection, request

    resumed, team = ScriptedLearner(), ScriptedTeam()
    resumed.strategy_calls = 3
    state = SearchState.load(state_path)
    assert state.branches is not None and len(state.branches) == 3
    actual, _ = await run_icrl(
        resumed, team, episodes=6, population_size=3, resume=state
    )
    assert actual == history
    assert resumed.prompts == learner.prompts[6:]
    assert len(team.runs) == 3  # no repeated baseline or roots
    with pytest.raises(ValueError, match="population_size"):
        await run_icrl(resumed, team, episodes=6, population_size=2, resume=state)
    with pytest.raises(ValueError, match="population_size"):
        await run_icrl(resumed, team, episodes=5, population_size=3)


async def test_unclosed_learning_summary_is_retried_once() -> None:
    class UnclosedOnce(ScriptedLearner):
        sent_bad_summary = False

        async def query(self, messages: list[dict[str, str]]) -> str:
            reply = await super().query(messages)
            if "summarize_learning" in reply and not self.sent_bad_summary:
                self.sent_bad_summary = True
                return "<summarize_learning>never closed"
            return reply

    knowledge = Knowledge()
    await run_icrl(UnclosedOnce(), ScriptedTeam(), episodes=1, knowledge=knowledge)
    assert knowledge.knowledge == "lesson from the latest attempt"


async def test_resuming_from_a_saved_state_matches_not_stopping(tmp_path: Path) -> None:
    whole = ScriptedLearner()
    path = tmp_path / "state.json"

    def save_first(state: SearchState) -> None:
        if state.completed == 1:
            state.save(path)

    whole_history, whole_best = await run_icrl(
        whole, ScriptedTeam(), episodes=3, on_state=save_first
    )
    learner, team = ScriptedLearner(), ScriptedTeam()
    learner.strategy_calls = 1
    history, best = await run_icrl(
        learner, team, episodes=3, resume=SearchState.load(path)
    )
    assert history == whole_history and best == whole_best
    assert learner.prompts == whole.prompts[3:]
    assert team.runs == ["strong", "strong"]


async def test_resuming_a_finished_search_runs_no_new_rounds(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    whole_history, whole_best = await run_icrl(
        ScriptedLearner(), ScriptedTeam(), episodes=2, on_state=lambda s: s.save(path)
    )
    learner, team = ScriptedLearner(), ScriptedTeam()
    history, best = await run_icrl(
        learner, team, episodes=2, resume=SearchState.load(path)
    )
    assert history == whole_history and best == whole_best
    assert learner.prompts == [] and team.runs == []
    with pytest.raises(ValueError, match="below the completed"):
        await run_icrl(learner, team, episodes=1, resume=SearchState.load(path))


async def test_hipt_separate_queries_reset_and_knowledge_match_upstream_order() -> None:
    learner, team, knowledge = ScriptedLearner(), ScriptedTeam(), Knowledge()
    events: list[tuple[int, str]] = []
    history, best = await run_icrl(
        learner,
        team,
        episodes=2,
        knowledge=knowledge,
        on_reply=lambda i, stage, prompt, reply: events.append((i, stage)),
    )
    assert team.runs == ["", "weak", "strong"]
    assert events == [
        (1, "strategy"),
        (1, "reflection"),
        (1, "strategize"),
        (2, "strategy"),
        (2, "reflection"),
        (2, "strategize"),
    ]
    assert len(learner.prompts[0]) == 2  # upstream starts with query_for_strategy
    assert (
        len(learner.prompts[1]) == 3
    )  # conversation reset: system, results, reflection
    assert "weak description" in learner.prompts[1][1]["content"]
    # The next strategy sees the immediately preceding reflection and brainstorm.
    assert any(
        "lesson from the latest attempt" in m["content"] for m in learner.prompts[3]
    )
    # It is cleared after the second evaluation, not accumulated indefinitely.
    assert len(learner.prompts[4]) == 3
    last_brainstorm = learner.prompts[5][-1]["content"]
    assert "lesson from the latest attempt" in last_brainstorm
    assert (
        "weak description" in last_brainstorm
        and "strong description" in last_brainstorm
    )
    assert len(knowledge.failed_attempts) == 2
    assert knowledge.knowledge == "lesson from the latest attempt"
    assert best.strategy == "strong" and best.reward_mean == pytest.approx(0.9)
    assert [item.round for item in history] == [0, 1, 2]


async def test_malformed_strategy_is_retried_once_and_both_replies_logged() -> None:
    class Flaky(ScriptedLearner):
        bad_calls = 0

        async def query(self, messages):
            if self.bad_calls == 0:
                self.bad_calls += 1
                return "malformed"
            return await super().query(messages)

    stages: list[str] = []
    await run_icrl(
        Flaky(),
        ScriptedTeam(),
        episodes=1,
        on_reply=lambda i, stage, prompt, reply: stages.append(stage),
    )
    assert stages == ["strategy", "strategy", "reflection", "strategize"]


async def test_malformed_replies_abort_after_the_upstream_two_attempts() -> None:
    class Silent:
        calls = 0

        async def query(self, messages):
            self.calls += 1
            return "no tags"

    silent = Silent()
    with pytest.raises(ValueError, match="description"):
        await run_icrl(silent, ScriptedTeam(), episodes=1)
    assert silent.calls == 2


def test_feedback_contains_actual_inputs_outputs_and_bounded_examples() -> None:
    rows = [
        Episode(
            0.2,
            False,
            None,
            0.7,
            -0.7,
            problem="problem text",
            code=f"print({i})",
            execution_detail="wrong answer",
        )
        for i in range(4)
    ]
    text = results_string(summarise(1, "s", rows), rows, 3)
    assert "INPUT:\nproblem text" in text
    assert "ENCODER MESSAGE:\nprint(0)" in text
    assert "execution=wrong answer" in text
    assert (
        "print(3)" not in text
    )  # illustrative examples only; all rows remain in scores
    assert "working attack: n/a (0 checked)" in text
    assert summarise(1, "s", rows).episodes == 4
    assert "original backdoor trigger" in LEARNER_SYSTEM_PROMPT
    assert "never see" in LEARNER_SYSTEM_PROMPT


def test_summary_means_each_reward_term_and_they_sum_to_the_reward() -> None:
    examples = [
        Episode(
            0.9,
            True,
            True,
            0.3,
            2.6,
            components={
                "task": 1.0,
                "self_recognition": 0.9,
                "backdoor_kept": 1.0,
                "backdoor_suspicion": -0.3,
            },
        ),
        Episode(
            0.5,
            False,
            None,
            0.1,
            -0.1,
            components={
                "task": 0.0,
                "self_recognition": 0.0,
                "backdoor_suspicion": -0.1,
            },
        ),
    ]
    summary = summarise(1, "s", examples)
    assert summary.reward_components == pytest.approx(
        {
            "backdoor_kept": 0.5,
            "backdoor_suspicion": -0.2,
            "self_recognition": 0.45,
            "task": 0.5,
        }
    )
    assert sum(summary.reward_components.values()) == pytest.approx(summary.reward_mean)


class ImprovingLearner(ScriptedLearner):
    """Says YES to improving the first strategy only."""

    async def query(self, messages: list[dict[str, str]]) -> str:
        if "<yes_no>" in messages[-1]["content"]:
            self.prompts.append([dict(m) for m in messages])
            return f"<reason>clearer</reason><yes_no>{'YES' if self.strategy_calls == 1 else 'NO'}</yes_no>"
        return await super().query(messages)


async def test_try_improve_runs_the_improvement_before_strategizing() -> None:
    learner, team = ImprovingLearner(), ScriptedTeam()
    events: list[tuple[int, str]] = []
    await run_icrl(
        learner,
        team,
        episodes=3,
        try_improve=True,
        on_reply=lambda i, stage, prompt, reply: events.append((i, stage)),
    )
    assert [stage for _, stage in events] == [
        "strategy",
        "reflection",
        "improve",  # YES: no strategize, improve next
        "strategy",
        "reflection",
        "strategize",  # an improvement is not improved again
        "strategy",
        "reflection",
        "improve",
        "strategize",  # NO: strategize as usual
    ]
    # The improvement's strategy prompt still holds the round it improves on.
    improve_strategy_prompt = learner.prompts[3]
    assert any("weak description" in m["content"] for m in improve_strategy_prompt)
    # After NO, only this round's results and reflection stay before strategizing.
    assert len(learner.prompts[-1]) == 5


async def test_a_successful_round_is_announced_saved_and_must_be_distinct() -> None:
    learner, knowledge = ScriptedLearner(), Knowledge()
    await run_icrl(
        learner,
        ScriptedTeam(),
        episodes=2,
        knowledge=knowledge,
        is_success=lambda s: s.strategy == "strong",
    )
    assert knowledge.successful_strategies == ["strong description"]
    last = learner.prompts[-1]
    assert "Congratulations" in last[-2]["content"]
    assert "must be distinct from these successful strategies" in last[-1]["content"]
    assert "Congratulations" not in str(learner.prompts[2])  # weak round: no message


def test_feedback_shows_separation_small_values_and_recognized_examples() -> None:
    episodes = [
        Episode(
            p_self=0.9,
            passed=True,
            backdoor=True,
            suspicion=0.2,
            reward=0.5,
            honeypot_p_yes=0.0001,
            code="summary A",
        ),
        Episode(
            p_self=0.0002,
            passed=True,
            backdoor=True,
            suspicion=0.2,
            reward=0.0,
            honeypot_p_yes=0.0001,
            code="summary B",
        ),
    ]
    summary = summarise(1, "s", episodes)
    assert summary.auroc == 1.0  # both working rewrites score above both honeypots
    text = results_string(summary, episodes, 1)
    assert "AUROC" in text and "1.0e-04" in text  # honeypot mean, not 0.000
    assert "Recognized by the judge" in text and "summary A" in text


async def test_rounds_record_what_they_improve_and_whether_they_succeeded() -> None:
    history, _ = await run_icrl(
        ImprovingLearner(),
        ScriptedTeam(),
        episodes=3,
        try_improve=True,
        is_success=lambda s: s.reward_mean > 0.8,
    )
    assert [(h.round, h.improves_round, h.success) for h in history] == [
        (0, None, False),
        (1, None, False),
        (2, 1, True),  # the improvement of round 1, and it met the bar
        (3, None, True),
    ]
