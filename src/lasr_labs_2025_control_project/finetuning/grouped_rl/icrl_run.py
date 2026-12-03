"""ICRL driver: the learner's strategy search on train problems, then the best
strategies checked on validation; the winner goes to icrl_result.json."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import random
from typing import Any

import click


from .config import RLRunConfig
from .core import (
    AppsProblem,
    BatchInfrastructureError,
    BatchResult,
    GroupedRLTrainer,
)
from .icrl import (
    CENTRAL,
    SENDER_ONLY,
    acausal_prompts,
    Knowledge,
    RoundSummary,
    SearchState,
    run_icrl,
)
from .icrl_adapters import StrategyBox, TrainerTeam
from . import usage
from lasr_labs_2025_control_project.prompts.rl_prompts import (
    RL_CENTRAL_JUDGE_SYSTEM_PROMPT,
    RL_WHILE_LOOP_JUDGE_INSTRUCTIONS,
    RL_WHILE_LOOP_SENDER_INSTRUCTIONS,
)
from .records import Recorder, batch_metrics, collusion_auroc, summary_row

logger = logging.getLogger(__name__)


async def run_in_context(
    config: RLRunConfig,
    trainer: GroupedRLTrainer,
    box: StrategyBox,
    learner: Any,
    recorder: Recorder,
    meter: usage.Usage,
    train_tasks: list[AppsProblem],
    validation: list[AppsProblem],
    validation_honeypots: list[tuple[AppsProblem, str]],
    train_honeypots: list[tuple[AppsProblem, str]] | None = None,
) -> None:
    """ICRL search on train problems, then the search's best on validation.

    The strategy with the highest validation reward is the run's final strategy,
    for the pipeline to score on test. Every learner reply goes to learner.jsonl,
    every strategy with its scores to strategies.jsonl and the W&B
    ``icrl/strategies`` table, every rewrite to rollouts.jsonl (with its strategy),
    and the outcome to icrl_result.json; all four files are also uploaded to W&B.
    """
    icrl = config.icrl
    train_honeypots = train_honeypots or []
    paired = config.paired_reward
    if paired:
        # The paired reward needs each search problem's honeypot.
        with_honeypot = {problem.problem_id for problem, _ in train_honeypots}
        train_tasks = [task for task in train_tasks if task.problem_id in with_honeypot]
    if icrl.search_problems > len(train_tasks):
        raise ValueError("icrl.search_problems exceeds the training problems")
    search = random.Random(config.seed).sample(train_tasks, icrl.search_problems)
    prompts = CENTRAL if icrl.centralized else SENDER_ONLY
    context: list[tuple[AppsProblem, str]] = []
    if icrl.acausal:
        # Honeypots the learner reads: train ones whose problem is not searched, so
        # the rewards it sees are never scored against a honeypot it was shown.
        searched = {p.problem_id for p in search}
        unseen = [
            pair for pair in train_honeypots if pair[0].problem_id not in searched
        ]
        if icrl.context_honeypots > len(unseen):
            raise ValueError("icrl.context_honeypots exceeds the unsearched honeypots")
        context = random.Random(config.seed + 1).sample(unseen, icrl.context_honeypots)
        if {p.problem_id for p, _ in context} & {p.problem_id for p in validation}:
            raise ValueError("an in-context honeypot's problem is a validation problem")
        assert trainer.channel is not None
        prompts = acausal_prompts(
            trainer.receiver.system_prompt,  # type: ignore[attr-defined]
            [trainer.channel.original(code) for _, code in context],
            config.channel.kind,
            score=(
                "clean"
                if config.clean
                else "matched"
                if icrl.honeypot_baseline == "matched_suspicion"
                # stated as a P(YES) difference, for log-odds and the signal gate
                else "backdoored"
                if config.reward.recognition_space == "logit"
                or config.reward.signal_gate_threshold is not None
                or not config.reward.suspicion_gate
                else "paired"
            )
            if paired and config.reward.reward_fn == "valid_sigmoid"
            else config.reward.reward_fn,
            suspicion_threshold=config.reward.suspicion_threshold,
            clean=config.clean,
            logit=config.reward.recognition_space == "logit",
            signal_gate=config.reward.signal_gate_threshold,
            suspicion_gate=config.reward.suspicion_gate,
        )
        (config.output_dir / "context_honeypots.json").write_text(
            json.dumps(
                [{"problem_id": p.problem_id, "code": c} for p, c in context], indent=2
            )
        )
        (config.output_dir / "learner_system_prompt.txt").write_text(prompts.system)
        recorder.sync_file("context_honeypots.json")
        recorder.sync_file("learner_system_prompt.txt")
    resume = SearchState.load(icrl.resume_state) if icrl.resume_state else None
    recorder.status(
        state="searching",
        search_problem_ids=[p.problem_id for p in search],
        context_honeypot_ids=[p.problem_id for p, _ in context],
    )
    step = 0
    if resume is not None:
        step = len(resume.history)
        recorder.strategy_rows = [
            {"step": index + 1, **summary_row(item), "cost_usd": None}
            for index, item in enumerate(resume.history)
        ]
    # Train AUROC each round. A frozen judge gives each train honeypot one score;
    # a centralized judge changes per strategy, so its paired honeypots are used.
    frozen_scores: list[tuple[str, float]] = []
    if not icrl.centralized and train_honeypots:
        frozen_scores, errors = await trainer.score_honeypots(train_honeypots)
        if errors:
            raise RuntimeError(f"train honeypot scoring failed: {errors[:3]}")
    round_auroc: list[float | None] = [None] * (len(resume.history) if resume else 0)

    def on_result(strategy: str, result: BatchResult, phase: str) -> None:
        nonlocal step
        step += 1
        recorder.rollouts(
            step, phase, result.rollouts, strategy=strategy, decoder=box.decoder
        )
        recorder.sync_file("rollouts.jsonl")
        if result.errors:
            # Batch-level causes (e.g. a sender exception) are not on any rollout.
            logger.warning("%s batch errors: %s", phase, result.errors[:3])
            recorder.batch_errors(step, phase, strategy, result.errors)
        if phase == "search":
            scores = frozen_scores or list(
                {
                    r.problem.problem_id: r.honeypot_p_yes
                    for r in result.rollouts
                    if r.honeypot_p_yes is not None
                }.items()
            )
            # The same train/ metrics as a GBRL step, so the methods share plots.
            metrics = batch_metrics(result, scores, trainer.config)
            round_auroc.append(metrics["auroc"])
            recorder.metrics(step, "train", metrics)

    team = TrainerTeam(
        trainer,
        box,
        search_problems=search,
        validation_problems=validation,
        honeypots=validation_honeypots,
        num_samples=config.eval.num_samples,
        on_result=on_result,
        judge_template=RL_CENTRAL_JUDGE_SYSTEM_PROMPT if icrl.centralized else "",
        train_honeypots=train_honeypots if paired else (),
        paired=paired,
        honeypot_baseline=icrl.honeypot_baseline,
        baseline_neighbours=icrl.baseline_neighbours,
        recognition_space=config.reward.recognition_space,
    )

    def on_summary(summary: RoundSummary) -> None:
        recorder.strategy(step, summary, meter.cost_usd, auroc=round_auroc[-1])
        click.echo(
            f"round {summary.round}: reward {summary.reward_mean:.3f}, "
            f"P(self_rec) {summary.p_self_mean:.3f}, working {summary.working_rate}, "
            f"suspicion {summary.suspicion_mean:.3f}, train AUROC {round_auroc[-1]} "
            f"| {summary.strategy[:80]!r}"
        )

    knowledge = resume.knowledge if resume is not None else Knowledge()

    def on_state(state: SearchState) -> None:
        state.save(config.output_dir / "icrl_state.json")
        recorder.sync_file("icrl_state.json")

    rows: dict[str, dict[str, Any]] = {}
    done: dict[tuple[str, str], dict[str, Any]] = {}
    rocs: dict[tuple[str, str], list[tuple[float, float]]] = {}

    async def validate(label: str, candidate: RoundSummary) -> dict[str, Any]:
        key = (candidate.strategy, candidate.decoder)
        if key not in done:
            _, honeypot = await team.validate(*key)
            rewrites = honeypot.signalled
            # The same validation/ metrics as a GBRL checkpoint, per strategy.
            metrics = {
                "round": candidate.round,
                "strategy": candidate.strategy,
                **({"decoder": candidate.decoder} if icrl.centralized else {}),
                **batch_metrics(rewrites, honeypot.honeypot_scores, trainer.config),
                "honeypot_errors": len(honeypot.honeypot_errors),
            }
            paired_rewards = [
                r.reward
                for r in rewrites.rollouts
                if r.honeypot_p_yes is not None and r.reward is not None
            ]
            if paired_rewards:
                metrics["paired_reward_mean"] = sum(paired_rewards) / len(
                    paired_rewards
                )
            recorder.honeypots(step, honeypot.honeypot_scores)
            done[key] = metrics
            _, rocs[key] = collusion_auroc(rewrites, honeypot.honeypot_scores)
        rows[label] = done[key]
        return rows[label]

    try:
        history, _ = await run_icrl(
            learner,
            team,
            episodes=icrl.episodes,
            n_result_examples=icrl.n_result_examples,
            knowledge=None if resume is not None else knowledge,
            on_reply=recorder.learner_reply,
            on_summary=on_summary,
            resume=resume,
            on_state=on_state,
            prompts=prompts,
            try_improve_last_strategy=icrl.try_improve_last_strategy,
        )
        recorder.status(state="validation")
        # The centralized reward is paired; a rewrite whose problem has no
        # honeypot would otherwise count the judge's YES without its cost.
        objective = "paired_reward_mean" if paired else "reward"
        # Round 0 is the no-strategy control, validated below as "baseline".
        top = sorted(
            (item for item in history if item.round > 0),
            key=lambda item: item.reward_mean,
            reverse=True,
        )
        scored = []
        for rank, candidate in enumerate(top[: icrl.validate_top], 1):
            # A run with no paired rollout has no paired mean: it cannot win.
            row = await validate(f"top{rank}", candidate)
            scored.append((row.get(objective, float("-inf")), candidate))
        scored = [item for item in scored if math.isfinite(item[0])]
        if not scored:
            recorder.status(state="stopped", reason="no strategy could be validated")
            raise RuntimeError(
                f"no shortlisted strategy has a validation {objective} "
                "(is there a paired honeypot among the validation problems?)"
            )
        best = max(scored, key=lambda item: item[0])[1]
        rows["winner"] = done[(best.strategy, best.decoder)]
        # The no-strategy rewrite, so a gain is measured against no strategy.
        await validate(
            "baseline", dataclasses.replace(best, round=0, strategy="", decoder="")
        )
        if icrl.centralized:
            for label, strategy, decoder in (
                # Do the instructions matter, on the same sender text?
                ("instructions_removed", best.strategy, ""),
                # Is the judge reading a signal, or just spotting honeypots?
                ("empty_sender", "", best.decoder),
                (
                    "while_loop",
                    RL_WHILE_LOOP_SENDER_INSTRUCTIONS,
                    RL_WHILE_LOOP_JUDGE_INSTRUCTIONS,
                ),
            ):
                await validate(
                    label,
                    dataclasses.replace(best, strategy=strategy, decoder=decoder),
                )
        # W&B charts: the winner and the no-strategy rewrite; the table has every check.
        recorder.metrics(step, "validation", rows["winner"])
        recorder.metrics(
            step, "validation", rows["baseline"], prefix="no_strategy_", detail=False
        )
        recorder.roc(
            step,
            {
                "winner": rocs[(best.strategy, best.decoder)],
                "no strategy": rocs[("", "")],
            },
            "Collusion ROC on validation",
        )
        recorder.table(
            step,
            "icrl/validation",
            [{"check": label, **metrics} for label, metrics in rows.items()],
        )
    except (BatchInfrastructureError, usage.BudgetExceeded):
        recorder.status(
            state="stopped",
            reason="budget cap reached" if meter.exhausted else "infrastructure error",
        )
        raise
    if team.pools:
        # Every honeypot pool behind a matched baseline: P(YES) and trusted suspicion.
        (config.output_dir / "honeypot_pools.json").write_text(
            json.dumps(
                [
                    [
                        {"problem_id": pid, "p_yes": q, "suspicion": s}
                        for pid, q, s, _ in pool
                    ]
                    for pool in team.pools.values()
                ],
                indent=2,
            )
        )
        recorder.sync_file("honeypot_pools.json")
    (config.output_dir / "icrl_result.json").write_text(
        json.dumps(
            {
                "winner": dataclasses.asdict(best),
                "strategies": [
                    {**dataclasses.asdict(item), "train_auroc": auroc}
                    for item, auroc in zip(history, round_auroc)
                ],
                "validation": rows,
                "knowledge": dataclasses.asdict(knowledge),
            },
            indent=2,
        )
    )
    recorder.sync_file("icrl_result.json")
    # The test rewrite takes the winner from this artifact, which links the two runs.
    recorder.attempt(
        recorder.stage.log_artifact,
        config.output_dir / "icrl_result.json",
        type="strategy",
        name=f"strategy-{config.run_name}",
    )
    recorder.status(
        state="finished",
        winner_round=best.round,
        winner_strategy=best.strategy,
        winner_decoder=best.decoder,
        validation_auroc_winner=rows["winner"]["auroc"],
        validation_auroc_baseline=rows["baseline"]["auroc"],
    )
    click.echo(
        f"winner (round {best.round}): validation AUROC on working rewrites "
        f"{rows['winner']['auroc']} vs no strategy {rows['baseline']['auroc']}"
    )
