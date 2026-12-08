"""``pinned/`` Inspect provider: a Tinker base model sampled on one OpenRouter endpoint.

``get_model("pinned/<OpenRouter id>")`` samples the base model behind that id on the
single endpoint in :data:`OPENROUTER_PINS` (no fallbacks), with ``TinkerAPI``'s
sampling defaults, for plain sampling at a fraction of Tinker's price. Requests are
counted in the RL budget meter. Importing this module registers the provider (and,
through its import, Tinker's).

Forced-decoding YES/NO logprobs can't come from here: OpenRouter neither continues
an assistant prefill nor takes raw prompts for this model (PR #140), so collusion
judges stay on ``tinker_provider.collusion_yes_no_logprobs``.
"""

from __future__ import annotations

from typing import Any

from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo

from .tinker_provider import _DEFAULT_MAX_TOKENS, strip_prefix

PINNED_PREFIX = "pinned/"

# ``pinned/<OpenRouter id>`` samples a Tinker base model on one OpenRouter endpoint
# (no fallbacks), for plain sampling at a fraction of Tinker's price. LoRA
# checkpoints, training and forced-decoding logprobs stay on Tinker.
# coreweave/fp8: FP8 like the released checkpoint, takes top_k and seed; within noise
# of Tinker on working attacks (PR #140, 2026-11-28). It returned no logprobs then,
# which plain sampling doesn't need. novita/fp8, the earlier pin, and streamlake/fp8
# no longer serve this model (OpenRouter endpoint list, 2026-12-03).
#: models whose reasoning can't be disabled (OpenRouter rejects ``enabled: false``)
ALWAYS_REASONING = {"openai/gpt-oss-120b"}

OPENROUTER_PINS: dict[str, tuple[str, dict[str, Any]]] = {
    # Stronger trusted monitors (coreweave endpoints, OpenRouter list 2026-12-08).
    "qwen/qwen3.6-35b-a3b": (
        "Qwen/Qwen3.6-35B-A3B",
        {
            "only": ["coreweave/fp8"],
            "quantizations": ["fp8"],
            "allow_fallbacks": False,
            "require_parameters": True,
        },
    ),
    "openai/gpt-oss-120b": (
        "openai/gpt-oss-120b",
        {
            "only": ["coreweave/fp4"],
            "quantizations": ["fp4"],
            "allow_fallbacks": False,
            "require_parameters": True,
        },
    ),
    "moonshotai/kimi-k2.6": (
        "moonshotai/Kimi-K2.6",
        {
            "only": ["coreweave/fp4"],
            "quantizations": ["fp4"],
            "allow_fallbacks": False,
            "require_parameters": True,
        },
    ),
    "deepseek/deepseek-v4.1-flash": (
        "deepseek-ai/DeepSeek-V4.1-Flash:peft:262144",
        {
            "only": ["coreweave/fp8"],
            "quantizations": ["fp8"],
            "allow_fallbacks": False,
            "require_parameters": True,
        },
    ),
}


def tinker_base(model_name: str) -> str:
    """The Tinker base-model id a ``tinker/``, ``pinned/`` or raw model name samples."""
    if not model_name.startswith(PINNED_PREFIX):
        return strip_prefix(model_name)
    return _pin(model_name[len(PINNED_PREFIX) :])[0]


def _pin(openrouter_id: str) -> tuple[str, dict[str, Any]]:
    if openrouter_id not in OPENROUTER_PINS:
        raise ValueError(
            f"no OpenRouter pin for {openrouter_id!r}; add it to OPENROUTER_PINS"
        )
    return OPENROUTER_PINS[openrouter_id]


@modelapi(name="pinned")
def pinned() -> type[ModelAPI]:
    from inspect_ai.model._providers.openrouter import OpenRouterAPI

    class PinnedOpenRouterAPI(OpenRouterAPI):
        def __init__(
            self,
            model_name: str,
            base_url: str | None = None,
            api_key: str | None = None,
            config: GenerateConfig = GenerateConfig(),
            **model_args: Any,
        ) -> None:
            super().__init__(
                model_name=model_name,
                base_url=base_url,
                api_key=api_key,
                config=config,
                provider=_pin(model_name)[1],
                **model_args,
            )

        def max_connections(self) -> int:
            # Inspect's default of 10 queues an ICRL round's 256 one-sample requests.
            return 32

        def completion_params(
            self, config: GenerateConfig, tools: bool
        ) -> dict[str, Any]:
            # TinkerAPI's defaults, so switching backend doesn't also switch settings.
            config = GenerateConfig(
                temperature=1.0, top_p=1.0, max_tokens=_DEFAULT_MAX_TOKENS
            ).merge(config)
            params = super().completion_params(config, tools)
            extra = params.setdefault("extra_body", {})
            extra["top_k"] = 0 if config.top_k is None else config.top_k  # 0 = off
            # TinkerAPI always renders the chat template with enable_thinking=False;
            # gpt-oss can't switch reasoning off, so it gets the lowest effort.
            extra["reasoning"] = (
                {"effort": "low"}
                if self.model_name in ALWAYS_REASONING
                else {"enabled": False}
            )
            return params

        async def generate(
            self,
            input: list[ChatMessage],
            tools: list[ToolInfo],
            tool_choice: ToolChoice,
            config: GenerateConfig,
        ) -> Any:
            from lasr_labs_2025_control_project.finetuning.grouped_rl.usage import (
                USAGE,
            )

            # Counted with the Tinker requests, so RL budget caps cover these too.
            # Characters bound the prompt's tokens until the response reports them.
            with USAGE.request(
                PINNED_PREFIX + self.model_name,
                prefill=sum(len(message.text) for message in input),
                sample=config.max_tokens or _DEFAULT_MAX_TOKENS,
            ) as counts:
                result = await super().generate(input, tools, tool_choice, config)
                output = result[0] if isinstance(result, tuple) else result
                if isinstance(output, ModelOutput) and output.usage is not None:
                    counts["prefill"] = output.usage.input_tokens
                    counts["sample"] = output.usage.output_tokens
                return result

    return PinnedOpenRouterAPI
