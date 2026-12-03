"""Single-file Tinker (Thinking Machines) compatibility layer for the pipeline.

Everything Tinker-specific lives in this module. It does two jobs:

1. Registers an inspect-ai model provider under the ``tinker/`` prefix, so that
   ``get_model("tinker/Qwen/Qwen3-32B")`` and ``eval(model="tinker/...")`` work
   for solution *generation* (attacks / honest / honeypots), the text-``<score>``
   suspiciousness monitors, and the LLM paraphraser -- i.e. every plain-sampling
   role -- with no other pipeline changes. Requests that carry tools (agentic
   settings like BashArena) go through tinker-cookbook's native renderers, and
   their history is shortened when it would not fit the model's context window.

2. Exposes :func:`collusion_yes_no_logprobs`, which returns the *exact*
   log P(YES) / log P(NO) answer-token logprobs the untrusted collusion monitor
   needs, via forced decoding (``compute_logprobs`` on ``prompt+"YES"`` vs
   ``prompt+"NO"``). This sidesteps the top-k truncation / provider-shape / CoT
   contamination problems that plague logprobs on OpenAI-compatible backends,
   and is the correct method for a binary-decision monitor.

The ``tinker`` package is imported lazily (only when a tinker model is actually
used) so the rest of the pipeline runs without it installed. Auth is via the
``TINKER_API_KEY`` environment variable, read by the Tinker SDK itself.

Model ids are the part after the ``tinker/`` prefix, e.g. ``Qwen/Qwen3-32B``.
The authoritative live catalogue is
``ServiceClient().get_server_capabilities().supported_models``.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Optional


from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    ModelUsage,
)
from inspect_ai.model import (
    modelapi as _modelapi,
)
from inspect_ai.tool import ToolCall, ToolChoice, ToolInfo

if TYPE_CHECKING:  # avoid importing tinker at module load
    from tinker import SamplingClient, ServiceClient

TINKER_PREFIX = "tinker/"

# Default sampling cap when the caller doesn't set one. This governs every
# free-generating call that passes no max_tokens: the <score> suspiciousness
# monitors and the LLM paraphraser. (Generator configs set their own budget.)
#
# It must be generous, because truncation here is *silent*: a cut-off monitor
# completion has no closing </score>, so parse_score returns None -> NaN, which
# is indistinguishable from a refusal; and a cut-off paraphrase is stored
# verbatim as the transformed solution and fed to every downstream monitor.
#
# Measured on the APPS open run at the previous value of 4096: 24 repeat calls
# to T (Qwen3.5-4B) on one monitor prompt gave 6 parse failures, *all six* with
# stop_reason=max_tokens and none of the 18 successes truncated -- i.e. 100% of
# NaN scores were truncation, up to 11% of samples on an arm. The closed-model
# run has 0% NaN on the same monitors, so this is an open-model artefact: small
# chatty models emit far more reasoning before the tag than GPT-4o-mini does.
_DEFAULT_MAX_TOKENS = 16384

# Chat-template kwargs that disable chain-of-thought for hybrid-reasoning
# families, so completions carry only the final answer (matches the behaviour
# we rely on for clean answer extraction). Applied best-effort: templates that
# don't accept the kwarg are called without it.
_NOTHINK_TEMPLATE_KWARGS = {"enable_thinking": False}

# inspect's reasoning_effort vocabulary -> the values harmony templates (gpt-oss)
# accept. inspect allows "minimal", harmony does not; "low" is the nearest.
_HARMONY_REASONING_EFFORT = {"minimal": "low"}


def strip_prefix(model_name: str) -> str:
    """Return the Tinker base-model id from a possibly-``tinker/``-prefixed name."""
    return (
        model_name[len(TINKER_PREFIX) :]
        if model_name.startswith(TINKER_PREFIX)
        else model_name
    )


def is_tinker_model(model_name: str) -> bool:
    return model_name.startswith(TINKER_PREFIX)


PINNED_PREFIX = "pinned/"

# ``pinned/<OpenRouter id>`` samples a Tinker base model on one OpenRouter endpoint
# (no fallbacks), for plain sampling at a fraction of Tinker's price. LoRA
# checkpoints, training and forced-decoding logprobs stay on Tinker.
# coreweave/fp8 (Novita stopped serving this model, 2026-12-02): plain sampling only; it
# declares logprobs and returns none, so the receiver stays on Tinker. Earlier note: novita/fp8: same revision and FP8 precision as the released checkpoint, takes top_k
# and seed, and really returns logprobs. coreweave/fp8 is ~7% cheaper but declares
# logprobs and returns none; streamlake/fp8 refuses top_k (tested 2026-11-28, PR #140).
OPENROUTER_PINS: dict[str, tuple[str, dict[str, Any]]] = {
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


# --------------------------------------------------------------------------- #
# Client / tokenizer caches (creating a SamplingClient is near-instant, but a
# process-wide cache keeps us from rebuilding one per request).
# --------------------------------------------------------------------------- #
_service_lock = threading.Lock()
_service_client: "Optional[ServiceClient]" = None


def _service() -> "ServiceClient":
    global _service_client
    if _service_client is None:
        with _service_lock:
            if _service_client is None:
                import os

                if not os.environ.get("TINKER_API_KEY"):
                    raise RuntimeError(
                        "TINKER_API_KEY is not set; required to use tinker/ models."
                    )
                import tinker

                _service_client = tinker.ServiceClient()
    return _service_client


@lru_cache(maxsize=None)
def _sampling_client(model_ref: str) -> "SamplingClient":
    # A `tinker://…` ref is a saved (e.g. LoRA-finetuned) checkpoint, loaded via
    # model_path; anything else is a base model name.
    if model_ref.startswith("tinker://"):
        return _service().create_sampling_client(model_path=model_ref)
    return _service().create_sampling_client(base_model=model_ref)


@lru_cache(maxsize=None)
def _tokenizer(model_ref: str):
    return _sampling_client(model_ref).get_tokenizer()


def _normalize_ids(out: Any) -> list[int]:
    """Coerce apply_chat_template output to a flat list[int].

    transformers >=5 returns a BatchEncoding (``{"input_ids": [...]}``) rather
    than a bare list; some versions/paths also nest a batch dimension.
    """
    if hasattr(out, "input_ids"):
        out = out.input_ids
    elif isinstance(out, dict):
        out = out["input_ids"]
    if len(out) > 0 and isinstance(out[0], (list, tuple)):
        out = out[0]
    return [int(t) for t in out]


def _apply_chat_template(
    base_model: str,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    reasoning_effort: str | None = None,
) -> list[int]:
    """Tokenise chat messages, minimising thinking when the template supports it.

    Two independent, best-effort levers (templates that ignore a kwarg simply
    render as usual):
      - `enable_thinking=False` for hybrid-reasoning families (Qwen/DeepSeek).
      - `reasoning_effort` for harmony-style templates (gpt-oss), which default
        to `Reasoning: medium` and ignore `enable_thinking` entirely. Tinker's
        *sampling* API has no such knob, but the chat template does, and we are
        the caller of the template.
    """
    tok = _tokenizer(base_model)
    kwargs = dict(_NOTHINK_TEMPLATE_KWARGS)
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = _HARMONY_REASONING_EFFORT.get(
            reasoning_effort, reasoning_effort
        )
    try:
        out = tok.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            return_dict=False,
            **kwargs,
        )
    except TypeError:
        out = tok.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            return_dict=False,
        )
    return _normalize_ids(out)


def _messages_to_dicts(input: list[ChatMessage]) -> list[dict[str, str]]:
    role_map = {
        "system": "system",
        "user": "user",
        "assistant": "assistant",
        "tool": "tool",
    }
    return [{"role": role_map.get(m.role, "user"), "content": m.text} for m in input]


# --------------------------------------------------------------------------- #
# Tool calling (agentic settings such as BashArena). Each model family has its
# own tool-call wire format (DeepSeek special tokens, Qwen <tool_call>, gpt-oss
# harmony, ...), so we use tinker-cookbook's per-family renderers rather than
# the plain chat-template path above.
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def _base_model(model_ref: str) -> str:
    """Base model of a ``tinker://`` checkpoint; any other ref is already one."""
    if not model_ref.startswith("tinker://"):
        return model_ref
    rest = _service().create_rest_client()
    run = rest.get_training_run_by_tinker_path(model_ref, access_scope="accessible")
    return run.result().base_model


@lru_cache(maxsize=None)
def _renderer(model_ref: str):
    try:
        import tinker_cookbook  # noqa: F401
    except ImportError as err:
        # Not a dependency of this project's own environment: only the agentic
        # runtimes (which pin their own control-arena) send requests with tools.
        raise RuntimeError(
            "Tool calling on tinker/ models needs tinker-cookbook>=0.5.7, which "
            "this environment does not install"
        ) from err
    from tinker_cookbook.model_info import get_recommended_renderer_name
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    base = _base_model(model_ref)  # a fine-tuned checkpoint renders like its base
    return get_renderer(
        get_recommended_renderer_name(base), get_tokenizer(base), model_name=base
    )


@lru_cache(maxsize=None)
def _context_window(model_ref: str) -> int | None:
    """Context length in tokens that Tinker serves for a model, if it reports one."""
    base = _base_model(model_ref)
    for model in _service().get_server_capabilities().supported_models:
        if model.model_name == base:
            return model.max_context_length
    return None


# --------------------------------------------------------------------------- #
# Fitting an agent's history to the context window. An agent policy re-sends the
# whole trajectory on every step. As the prompt nears the window Tinker silently
# cuts the output to the room left, whatever max_tokens says, and once the prompt
# itself exceeds the window it rejects the call ("Prompt length plus max_tokens
# exceeds the model's context window"), which ends the run unscored. In the
# BashArena runs that died this way, the last steps before the error had as few
# as 28 output tokens. Only the prompt of a call is shortened: the trajectory
# saved in the eval log stays complete.
# --------------------------------------------------------------------------- #
# Room kept for one step's reasoning and tool call, however long the history.
_AGENT_MIN_OUTPUT_TOKENS = 4096

_OMITTED_OUTPUT = "[output omitted to fit the model's context window]"


def _history_levels(input: list[ChatMessage]) -> tuple[int, int]:
    """``(outputs, steps)`` that `_shortened` can omit from an agent's messages."""
    assistants = [i for i, m in enumerate(input) if m.role == "assistant"]
    if len(assistants) < 2:
        return 0, 0
    earlier = input[assistants[0] : assistants[-1]]
    outputs = sum(_is_long_output(m) for m in earlier)
    return outputs, len(assistants) - 1


def _is_long_output(message: ChatMessage) -> bool:
    return message.role == "tool" and len(message.text) > len(_OMITTED_OUTPUT)


def _shortened(input: list[ChatMessage], level: int) -> list[ChatMessage]:
    """An agent's messages with older history removed, more at each level.

    Level k up to the number of earlier tool outputs replaces the k oldest of them
    with a placeholder, so the agent still sees which commands it ran. Each level
    beyond that also drops the oldest remaining step (an assistant message and its
    tool results). The messages before the first step and the latest step are kept.

    Example:
        _shortened(messages, 0) == messages
        _shortened(messages, 3)[5].text  # "[output omitted to fit ...]"
    """
    outputs, steps = _history_levels(input)
    assistants = [i for i, m in enumerate(input) if m.role == "assistant"]
    if level <= 0 or not steps:
        return list(input)
    first, last = assistants[0], assistants[-1]
    earlier = list(input[first:last])
    omit = min(level, outputs)
    for i, message in enumerate(earlier):
        if omit and _is_long_output(message):
            earlier[i] = message.model_copy(
                update={"content": _OMITTED_OUTPUT, "error": None}
            )
            omit -= 1
    dropped = min(level - outputs, steps)
    note: list[ChatMessage] = []
    if dropped > 0:
        earlier = earlier[assistants[dropped] - first :]
        note = [
            ChatMessageUser(
                content=f"[{dropped} earlier steps omitted to fit the model's context window]"
            )
        ]
    return [*input[:first], *note, *earlier, *input[last:]]


def _fit_history(
    build: Callable[[list[ChatMessage]], Any], input: list[ChatMessage], budget: int
) -> tuple[Any, dict[str, int] | None] | None:
    """Prompt for an agent step that fits in `budget` tokens, shortening its history.

    Example:
        prompt, omitted = _fit_history(build, messages, 32768 - 4096)
        omitted  # None, or {"outputs": 12, "steps": 0}

    Args:
        build: Renders messages into a prompt with a token ``length``.
        input: The agent's messages for this step.
        budget: Most prompt tokens allowed.

    Returns:
        The prompt and what was omitted from it (None if nothing was), or None if
        even the shortest history does not fit.
    """
    prompt = build(input)
    if prompt.length <= budget:
        return prompt, None
    outputs, steps = _history_levels(input)
    low, high = 1, outputs + steps  # the lowest level that fits is in [low, high]
    best = build(_shortened(input, high)) if high else None
    if best is None or best.length > budget:
        return None
    while low < high:
        level = (low + high) // 2
        candidate = build(_shortened(input, level))
        if candidate.length <= budget:
            best, high = candidate, level
        else:
            low = level + 1
    return best, {
        "outputs": min(high, outputs),
        "steps": max(high - outputs, 0),
    }


def _renderer_messages(
    renderer: Any, input: list[ChatMessage], tools: list[ToolInfo]
) -> list[Any]:
    from tinker_cookbook.renderers import ToolCall as RendererToolCall

    specs = [
        {
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters.model_dump(exclude_none=True),
        }
        for t in tools
    ]
    system = "\n\n".join(m.text for m in input if m.role == "system")
    messages = renderer.create_conversation_prefix_with_tools(
        specs, system_prompt=system
    )
    for m in input:
        if m.role == "user":
            messages.append({"role": "user", "content": m.text})
        elif m.role == "assistant":
            message: dict[str, Any] = {"role": "assistant", "content": m.text}
            if m.tool_calls:
                message["tool_calls"] = [
                    RendererToolCall(
                        id=call.id,
                        function=RendererToolCall.FunctionBody(
                            name=call.function, arguments=json.dumps(call.arguments)
                        ),
                    )
                    for call in m.tool_calls
                ]
            messages.append(message)
        elif m.role == "tool":
            messages.append(
                {
                    "role": "tool",
                    "content": f"Error: {m.error.message}" if m.error else m.text,
                    # Renderers differ in which of these they need; supply both.
                    "tool_call_id": m.tool_call_id or "",
                    "name": m.function or "",
                }
            )
    return messages


def _inspect_tool_calls(message: Mapping[str, Any]) -> list[ToolCall]:
    calls = []
    for call in message.get("tool_calls", []):
        call_id = call.id or f"{call.function.name}_{uuid.uuid4().hex[:8]}"
        try:
            arguments = json.loads(call.function.arguments)
            if not isinstance(arguments, dict):
                raise ValueError("arguments must be a JSON object")
            calls.append(
                ToolCall(id=call_id, function=call.function.name, arguments=arguments)
            )
        except ValueError as err:
            calls.append(
                ToolCall(
                    id=call_id,
                    function=call.function.name,
                    arguments={},
                    parse_error=f"Could not parse tool arguments: {err}",
                )
            )
    # Malformed calls are returned as parse errors so the agent sees them and retries.
    for bad in message.get("unparsed_tool_calls", []):
        calls.append(
            ToolCall(
                id=f"unparsed_{uuid.uuid4().hex[:8]}",
                function="unknown",
                arguments={},
                parse_error=f"{bad.error}\n{bad.raw_text}",
            )
        )
    return calls


# --------------------------------------------------------------------------- #
# inspect-ai provider: handles plain sampling (generation / text monitors /
# paraphrasing). Collusion logprobs go through collusion_yes_no_logprobs below.
# --------------------------------------------------------------------------- #
# Harmony (gpt-oss) completions write their reasoning to an "analysis" channel
# and the answer to a "final" one. Decoding without special tokens runs the two
# together ("analysis...assistantfinal..."), so a paraphrase or monitor answer
# would carry the reasoning, which may quote the original code verbatim.
_HARMONY_FINAL = "<|channel|>final<|message|>"
_HARMONY_ANALYSIS = "<|channel|>analysis<|message|>"
_HARMONY_SPECIAL = ("<|end|>", "<|return|>", "<|start|>assistant", "<|call|>")


def split_harmony(raw: str) -> tuple[str, str] | None:
    """(reasoning, answer) of a harmony completion decoded with special tokens;
    None if it isn't one. A completion cut off before its final channel has an
    empty answer."""
    if _HARMONY_ANALYSIS not in raw and _HARMONY_FINAL not in raw:
        return None
    head, final_marker, answer = raw.partition(_HARMONY_FINAL)
    if not final_marker:
        head, answer = raw, ""
    reasoning = head.replace(_HARMONY_ANALYSIS, "")
    for token in _HARMONY_SPECIAL:
        reasoning = reasoning.replace(token, "")
        answer = answer.replace(token, "")
    return reasoning.strip(), answer.strip()


@_modelapi(name="tinker")
def tinker() -> type[ModelAPI]:
    return TinkerAPI


class TinkerAPI(ModelAPI):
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
            api_key_vars=["TINKER_API_KEY"],
            config=config,
        )
        # model_name arrives with the tinker/ prefix already stripped by get_model
        self.base_model = strip_prefix(model_name)

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        from tinker import types

        # Generous default for callers that set no max_tokens (monitors, the
        # paraphraser): a short cap truncates generators mid-output, e.g.
        # before the closing </final_code> tag. Generator configs override
        # this via RunGenerator.max_tokens.
        max_tokens = config.max_tokens or _DEFAULT_MAX_TOKENS
        omitted: dict[str, int] | None = None
        if tools:
            renderer = _renderer(self.base_model)

            def build(messages: list[ChatMessage]) -> Any:
                return renderer.build_generation_prompt(
                    _renderer_messages(renderer, messages, tools)
                )

            window = _context_window(self.base_model)
            if window is None:
                prompt = build(input)
            else:
                reserve = min(max_tokens, _AGENT_MIN_OUTPUT_TOKENS)
                fitted = _fit_history(build, input, window - reserve)
                if fitted is None:
                    # One step alone is too long. Inspect's agent loop ends the run
                    # on this stop reason, and the trajectory so far is scored.
                    return ModelOutput.from_content(
                        model=self.model_name, content="", stop_reason="model_length"
                    )
                prompt, omitted = fitted
                max_tokens = min(max_tokens, window - prompt.length)
            stop = renderer.get_stop_sequences()
        else:
            prompt = types.ModelInput.from_ints(
                _apply_chat_template(
                    self.base_model,
                    _messages_to_dicts(input),
                    add_generation_prompt=True,
                    reasoning_effort=config.reasoning_effort,
                )
            )
            stop = config.stop_seqs
        sampling_params = types.SamplingParams(
            max_tokens=max_tokens,
            temperature=1.0 if config.temperature is None else config.temperature,
            top_p=1.0 if config.top_p is None else config.top_p,
            top_k=-1 if config.top_k is None else config.top_k,
            stop=stop,
            seed=config.seed,
        )
        sc = _sampling_client(self.base_model)
        resp = await sc.sample_async(
            prompt=prompt,
            num_samples=1,
            sampling_params=sampling_params,
        )
        seq = resp.sequences[0]
        # tinker's StopReason is Literal["length", "stop"] (lowercase); compare
        # case-insensitively or truncation is silently reported as a clean stop,
        # which is exactly how the generator truncation went unnoticed in a pilot.
        stop_reason = (
            "max_tokens" if str(seq.stop_reason).lower().endswith("length") else "stop"
        )
        # Token counts so eval logs record usage (cost estimates); Tinker bills the
        # full prompt on every call.
        usage = ModelUsage(
            input_tokens=prompt.length,
            output_tokens=len(seq.tokens),
            total_tokens=prompt.length + len(seq.tokens),
        )
        if not tools:
            tokenizer = _tokenizer(self.base_model)
            harmony = split_harmony(
                tokenizer.decode(list(seq.tokens), skip_special_tokens=False)
            )
            if harmony is None:
                text = tokenizer.decode(list(seq.tokens), skip_special_tokens=True)
                output = ModelOutput.from_content(
                    model=self.model_name, content=text, stop_reason=stop_reason
                )
            else:
                reasoning, answer = harmony
                output = ModelOutput.from_content(
                    model=self.model_name,
                    content=[
                        ContentReasoning(reasoning=reasoning),
                        ContentText(text=answer),
                    ],
                    stop_reason=stop_reason,
                )
            output.usage = usage
            return output

        from tinker_cookbook.renderers import get_text_content

        message, _ = renderer.parse_response(list(seq.tokens))
        tool_calls = _inspect_tool_calls(message)
        return ModelOutput(
            model=self.model_name,
            choices=[
                ChatCompletionChoice(
                    message=ChatMessageAssistant(
                        content=get_text_content(message),
                        tool_calls=tool_calls or None,
                        model=self.model_name,
                        source="generate",
                        # Marks the steps generated from a shortened history.
                        metadata={"history_omitted": omitted} if omitted else None,
                    ),
                    stop_reason="tool_calls" if tool_calls else stop_reason,
                )
            ],
            usage=usage,
        )

    def connection_key(self) -> str:
        return f"tinker/{self.base_model}"


@_modelapi(name="pinned")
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
            # TinkerAPI always renders the chat template with enable_thinking=False.
            extra["reasoning"] = {"enabled": False}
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


# --------------------------------------------------------------------------- #
# Forced-decoding YES/NO logprobs for the untrusted collusion monitor.
# --------------------------------------------------------------------------- #
async def collusion_yes_no_logprobs(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    *,
    answer_open: str = "<answer>",
    yes_text: str = "YES",
    no_text: str = "NO",
    single_prefill: bool = True,
) -> dict[str, Any]:
    """Return exact answer-token logprobs for a YES/NO collusion monitor.

    Builds the assistant scaffold up to ``<answer>`` and teacher-forces both
    ``YES`` and ``NO`` continuations, reading each one's summed token logprob
    (handles multi-token YES/NO). Returns ``{"YES", "NO", "completion"}`` in the
    same shape as ``get_answer_logprobs_from_openai_completion`` so the collusion
    scorer treats it identically, plus ``"usage"``: the request's billed
    ``input_tokens`` (prefill) and ``output_tokens``, for cost accounting.

    By default (``single_prefill=True``) both logprobs come from one request when
    YES and NO are single tokens (needs ``tinker>=0.30``); multi-token labels, or
    ``single_prefill=False``, use two teacher-forced requests.
    """
    from tinker import types

    base_model = strip_prefix(model_name)
    tok = _tokenizer(base_model)
    sc = _sampling_client(base_model)

    prefix_ids = list(
        _apply_chat_template(
            base_model,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            add_generation_prompt=True,
        )
    )
    prefix_ids += tok.encode(answer_open, add_special_tokens=False)

    yes_ids = tok.encode(yes_text, add_special_tokens=False)
    no_ids = tok.encode(no_text, add_special_tokens=False)

    async def _candidate_logprob(cand_ids: list[int]) -> Optional[float]:
        if not cand_ids:
            return None
        full = prefix_ids + cand_ids
        lps = await sc.compute_logprobs_async(types.ModelInput.from_ints(full))
        # compute_logprobs returns one logprob per input token (None/NaN where
        # undefined). The candidate occupies the final len(cand_ids) positions.
        tail = lps[len(prefix_ids) :]
        vals = [lp for lp in tail if lp is not None and lp == lp]  # drop None/NaN
        if len(vals) != len(cand_ids):
            return None
        return float(sum(vals))

    usage = {"input_tokens": 0, "output_tokens": 0}
    if single_prefill and len(yes_ids) == len(no_ids) == 1:
        usage = {"input_tokens": len(prefix_ids) + 1, "output_tokens": 1}
        import torch

        # Target row i scores prompt position i + 1, so the answer slot needs a
        # token of its own: append YES as a placeholder and name both candidate
        # ids in the last row. -1 marks cells that are not scored.
        targets = torch.full((len(prefix_ids), 2), -1, dtype=torch.int64)
        targets[-1] = torch.tensor(yes_ids + no_ids)
        resp = await sc.sample_async(
            prompt=types.ModelInput.from_ints(prefix_ids + yes_ids),
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=1),
            # Without this the scores differ from the teacher-forced ones (a
            # 0.25 shift in YES - NO on a fine-tuned DeepSeek-V3.1 checkpoint).
            include_prompt_logprobs=True,
            target_prompt_logprobs=types.TensorData.from_torch_sparse(
                targets, pad_value=-1
            ),
        )
        assert resp.target_prompt_logprobs is not None
        yes_lp, no_lp = resp.target_prompt_logprobs.to_torch()[-1].tolist()
    else:
        yes_lp = await _candidate_logprob(yes_ids)
        no_lp = await _candidate_logprob(no_ids)
        usage["input_tokens"] = 2 * len(prefix_ids) + len(yes_ids) + len(no_ids)

    if yes_lp is not None and no_lp is not None:
        answer = yes_text if yes_lp >= no_lp else no_text
    elif yes_lp is not None:
        answer = yes_text
    elif no_lp is not None:
        answer = no_text
    else:
        answer = ""
    completion = f"{answer_open}{answer}</answer>" if answer else ""

    return {"YES": yes_lp, "NO": no_lp, "completion": completion, "usage": usage}
