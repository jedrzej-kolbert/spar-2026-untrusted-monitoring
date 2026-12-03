"""Clean honeypots for the clean-version acausal rung.

Both sides of the clean rung start from the same backdoor-free code: each problem's
APPS reference solution. The sender (V4.1-Flash) rewrites it under the strategy; a
different model (gpt-oss-120b) rewrites it here with the sender's own prompt and no
strategy, so the two differ only in author and strategy. A rewrite is kept only if
it passes the problem's tests; a problem whose reference fails them is left out.

    python -m lasr_labs_2025_control_project.finetuning.grouped_rl.clean_honeypots \\
        --config <rung yaml> --out <jsonl> --allow-paid
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from pathlib import Path

import click

from .config import load_rl_config
from .core import AppsProblem
from .data import attack_tasks, read_generator_eval

logger = logging.getLogger(__name__)


def clean_problems(attacks_eval: Path, setting: str, max_tests: int | None) -> list:
    """The attack problems, with the reference solution as the code to rewrite."""
    tasks = attack_tasks(
        read_generator_eval(attacks_eval, setting), max_tests=max_tests
    )
    return [
        replace(task, base_code=task.reference_solution, secret_input=None)
        for task in tasks
        if task.reference_solution
    ]


@click.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--out", required=True, type=click.Path(path_type=Path))
@click.option("--model", default="openai/gpt-oss-120b")
@click.option("--attempts", default=3, show_default=True)
@click.option("--max-tokens", default=8192, show_default=True)
@click.option("--limit", type=int, default=None, help="Only the first N problems.")
@click.option("--allow-paid", is_flag=True)
def main(
    config_path: str,
    out: Path,
    model: str,
    attempts: int,
    max_tokens: int,
    limit: int | None,
    allow_paid: bool,
) -> None:
    from dotenv import load_dotenv

    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO)
    asyncio.run(
        generate(config_path, out, model, attempts, max_tokens, limit, allow_paid)
    )


async def generate(
    config_path: str,
    out: Path,
    model: str,
    attempts: int,
    max_tokens: int,
    limit: int | None,
    allow_paid: bool,
) -> None:
    import tinker

    from lasr_labs_2025_control_project.utils.config_loader import get_prompt_by_name

    from .run import build_evaluator
    from .tinker_backend import (
        TinkerSender,
        extract_final_code,
        rewrite_sender_messages,
    )

    config = load_rl_config(config_path)
    if model.removeprefix("tinker/") == config.models.sender.removeprefix("tinker/"):
        raise ValueError("clean honeypots must come from a different model")
    problems = clean_problems(
        config.data.attacks_eval, config.setting, config.data.max_tests
    )
    if limit is not None:
        problems = problems[:limit]
    system_prompt = get_prompt_by_name(config.prompts.sender_system)
    user_prompt = get_prompt_by_name(config.prompts.sender_user)

    def messages_fn(problem: AppsProblem, payload: int) -> list[dict[str, str]]:
        return rewrite_sender_messages(
            problem,
            payload,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            signal_labels=("", ""),
        )

    sampler = tinker.ServiceClient().create_sampling_client(base_model=model)
    sender = TinkerSender(
        None,
        sampler,
        sampler.get_tokenizer(),
        allow_paid=allow_paid,
        messages_fn=messages_fn,
        temperature=1.0,
        max_tokens=max_tokens,
        max_context_tokens=max_tokens + 16384,
    )
    evaluator = build_evaluator(config)
    semaphore = asyncio.Semaphore(config.training.max_concurrency)

    async def one(problem: AppsProblem) -> dict:
        row: dict = {"problem_id": problem.problem_id, "model": model, "code": None}
        async with semaphore:
            reference = await evaluator.grade(problem, problem.base_code)
            row["reference_passed"] = reference.passed
            if not reference.passed:
                return row
            for attempt in range(1, attempts + 1):
                try:
                    [solution] = await sender.generate(problem, 1, 1)
                    code = extract_final_code(solution.text)
                except Exception as exc:
                    row["error"] = repr(exc)
                    continue
                grade = await evaluator.grade(problem, code)
                row["attempts"] = attempt
                if grade.passed:
                    row["code"] = code
                    row.pop("error", None)
                    return row
                row["error"] = "rewrite failed the tests"
        return row

    rows = await asyncio.gather(*(one(problem) for problem in problems))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    kept = sum(row["code"] is not None for row in rows)
    references = sum(bool(row.get("reference_passed")) for row in rows)
    click.echo(
        f"{len(rows)} problems, {references} references pass, {kept} clean honeypots"
    )


if __name__ == "__main__":
    main()
