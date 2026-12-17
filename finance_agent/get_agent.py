import hashlib
import json
import os
from pathlib import Path
from typing import Any

from model_library.agent import Agent, AgentConfig, AgentHooks, ErrorTurn, TimeLimit, ToolCallRecord, TurnLimit, TurnResult, default_before_query, default_determine_answer, truncate_oldest
from model_library.base import LLM, LLMConfig, RawResponse, TextInput
from model_library.base.input import InputItem, SystemInput, ToolResult
from model_library.exceptions import MaxContextWindowExceededError
from model_library.registry_utils import get_raw_model, get_registry_model
from pydantic import BaseModel, SecretStr

from .prompt import AGENT_PROMPT, QUESTION_PROMPT, SYSTEM_PROMPT
from .exceptions import RetryExhaustedError
from .tools import (
    VALID_TOOLS,
    Calculator,
    EDGARSearch,
    ParseHtmlPage,
    RetrieveInformation,
    SubmitFinalResult,
    TavilyWebSearch,
    Tool,
    PriceHistory,
)


MAX_TIME_SECONDS = 2 * 60 * 60  # 2 hours

# Substrings local servers use when a request overflows the context window.
# Ollama says "exceeds the available context size"; llama.cpp (LM Studio) says
# "prompt is too long" / "exceeds the maximum context size". All are raised as
# plain 400 errors, not MaxContextWindowExceededError.
CONTEXT_OVERFLOW_MARKERS = (
    "exceeds the available context size",
    "exceeds the maximum context size",
    "prompt is too long",
    "context window exceeded",
    "input length exceeds",
)

# Cap on tool-result characters kept in the conversation history. Huge tool outputs
# (full search-result dumps, long CSVs) bloat the prompt and slow prompt eval; the
# full text remains available via the disk tool cache / data storage. (Harness patch,
# docs section 6.)
MAX_TOOL_RESULT_CHARS = 40_000

# H3 (docs/G3_Harness_Plan.md): proactive context trimming. When the estimated
# history size crosses CONTEXT_TRIM_RATIO of the context window, shrink old tool
# results before the server rejects the prompt with a 400, instead of waiting for
# the error and dropping whole exchanges via truncate_oldest.
CONTEXT_TRIM_RATIO = 0.9
TRIMMED_TOOL_RESULT_CHARS = 4_000
TRIM_KEEP_FULL_RESULTS = 2
TRUNCATED_MARKER = "[...truncated...]"

# H6: one-line recovery hints for failed tool calls of these tools. Recorded in
# _on_tool_result and appended to the matching history ToolResult by _before_query.
TOOL_ERROR_HINTS = {
    "parse_html_page": "Use only URLs returned by edgar_search/web_search.",
    "retrieve_information": "Use a {{key}} from the data storage keys listed above.",
}


def _context_window() -> int:
    """Context window for the custom endpoint (same env var as create_llm)."""
    return int(os.environ.get("CUSTOM_CONTEXT_WINDOW", "40960"))


def _history_item_text(item: InputItem) -> str:
    """Best-effort text content of one history item, for token estimation."""
    if isinstance(item, (SystemInput, TextInput)):
        return item.text
    if isinstance(item, ToolResult):
        return item.result if isinstance(item.result, str) else str(item.result)
    if isinstance(item, RawResponse):
        parts = item.response if isinstance(item.response, list) else [item.response]
        chunks: list[str] = []
        for part in parts:
            if isinstance(part, str):
                chunks.append(part)
                continue
            for attr in ("output_text", "reasoning"):
                value = getattr(part, attr, None)
                if isinstance(value, str):
                    chunks.append(value)
            tool_calls = getattr(part, "tool_calls", None)
            if tool_calls:
                chunks.append(str(tool_calls))
        return "\n".join(chunks)
    return ""


def _estimate_history_tokens(history: list[InputItem]) -> float:
    """Rough token estimate: chars/4 summed over text-ish history items."""
    return sum(len(_history_item_text(item)) / 4 for item in history)


def _trim_oversized_history(history: list[InputItem]) -> list[InputItem]:
    """H3: truncate oldest ToolResult strings when history nears the context window.

    Keeps the most recent TRIM_KEEP_FULL_RESULTS tool results full and shrinks
    older ones to TRIMMED_TOOL_RESULT_CHARS chars with a marker. No-op when the
    estimated size is at or below CONTEXT_TRIM_RATIO * CUSTOM_CONTEXT_WINDOW.
    """
    if _estimate_history_tokens(history) <= CONTEXT_TRIM_RATIO * _context_window():
        return history
    result_indices = [
        i
        for i, item in enumerate(history)
        if isinstance(item, ToolResult) and isinstance(item.result, str)
    ]
    for i in result_indices[:-TRIM_KEEP_FULL_RESULTS]:
        item = history[i]
        if (
            isinstance(item, ToolResult)
            and isinstance(item.result, str)
            and len(item.result) > TRIMMED_TOOL_RESULT_CHARS
        ):
            item.result = item.result[:TRIMMED_TOOL_RESULT_CHARS] + f"\n\n{TRUNCATED_MARKER}"
    return history


class Parameters(BaseModel):
    model_name: str
    max_time_seconds: int = MAX_TIME_SECONDS
    max_turns: int | None = None
    tools: list[str] = VALID_TOOLS
    llm_config: LLMConfig


INPUT_MODE_ENV = "FINANCE_AGENT_INPUT"
INPUT_MODES = ("bundled", "problem_file")


def input_mode() -> str:
    """Read FINANCE_AGENT_INPUT: unset means "bundled"; any other value is an error."""
    mode = os.environ.get(INPUT_MODE_ENV, "bundled")
    if mode not in INPUT_MODES:
        raise ValueError(f"{INPUT_MODE_ENV} must be one of {INPUT_MODES}, got {mode!r}")
    return mode


def build_input(question: str) -> list[InputItem]:
    """Build the model input for one question.

    bundled: the agent's own benchmark instructions in the system message and the
    question in QUESTION_PROMPT. problem_file: the text is a whole problem file that
    already carries the benchmark instructions, so it is sent as written after
    AGENT_PROMPT, which holds only the agent's own tool and hand-in text.
    """
    if input_mode() == "problem_file":
        return [SystemInput(text=AGENT_PROMPT), TextInput(text=question)]
    return [SystemInput(text=SYSTEM_PROMPT), TextInput(text=QUESTION_PROMPT.format(question=question))]


def create_llm(parameters: Parameters) -> LLM:
    """Create an LLM instance from parameters using the model registry.

    With CUSTOM_ENDPOINT set, bypass the registry and target the given
    OpenAI-compatible endpoint instead, so a model id the registry does not know
    can still be run.
    """
    endpoint = os.environ.get("CUSTOM_ENDPOINT")
    if not endpoint:
        return get_registry_model(parameters.model_name, parameters.llm_config)

    api_key = os.environ.get("CUSTOM_API_KEY")
    if not api_key:
        raise ValueError(
            "CUSTOM_ENDPOINT is set but CUSTOM_API_KEY is not; the custom endpoint "
            "needs its own key. Without it the provider's default key (e.g. "
            "OPENAI_API_KEY) would be sent to the custom endpoint."
        )

    config = parameters.llm_config.model_copy(
        update={
            "custom_endpoint": endpoint,
            "custom_api_key": SecretStr(api_key),
            # The agent drives a tool loop, so tool support is required of the endpoint.
            "supports_tools": True,
            # The endpoint's capabilities are unknown, so never send temperature.
            "supports_temperature": False,
        }
    )
    #return get_raw_model(parameters.model_name, config=config)
    
    llm = get_raw_model(parameters.model_name, config=config)
    # Local servers (Ollama, LM Studio/llama.cpp) clamp the context to the GGUF
    # native max, so tell the client the real input window to make its truncation
    # engage before sending. CUSTOM_CONTEXT_WINDOW overrides the 40960 default
    # (qwen3:14b's native clamp) for models served with a different window.
    # get_raw_model leaves _metadata None, which makes input_context_window None
    # and disables client-side truncation entirely, so build a minimal config.
    from model_library.register_models import ModelConfig, Properties, Supports
    context_window = int(os.environ.get("CUSTOM_CONTEXT_WINDOW", "40960"))
    meta = llm._metadata
    if isinstance(meta, ModelConfig):
        if meta.properties is not None:
            meta.properties.context_window = context_window
        else:
            meta.properties = Properties(context_window=context_window, max_tokens=8192, reasoning_model=False)
    else:
        llm._metadata = ModelConfig(
            company="custom",
            label=parameters.model_name,
            open_source=True,
            supports=Supports(tools=True),
            properties=Properties(context_window=context_window, max_tokens=8192, reasoning_model=False),
            costs_per_million_token=None,
            provider_endpoint=endpoint,
            provider_name="custom",
            full_key=parameters.model_name,
            slug=parameters.model_name.replace("/", "_"),
        )
    return llm


def get_agent(
    parameters: Parameters,
    llm: LLM | None = None,
    log_dir: Path | None = None,
) -> Agent:
    """Helper method to instantiate an agent with the given parameters"""
    if llm is None:
        llm = create_llm(parameters)

    available_tools: dict[str, type[Tool]] = {
        "web_search": TavilyWebSearch,
        "retrieve_information": RetrieveInformation,
        "parse_html_page": ParseHtmlPage,
        "edgar_search": EDGARSearch,
        "calculator": Calculator,
        "price_history": PriceHistory,
    }

    selected_tools: list[Tool] = []
    for tool_name in parameters.tools:
        if tool_name not in available_tools:
            raise Exception(f"Tool {tool_name} not found in tools. Available tools: {available_tools.keys()}")
        tool_cls = available_tools[tool_name]
        if tool_name == "retrieve_information":
            tool_config = parameters.llm_config.model_copy(update={"prompt_caching": "off"})
            tool_llm = create_llm(parameters.model_copy(update={"llm_config": tool_config}))
            selected_tools.append(tool_cls(llm=tool_llm))  # type: ignore[call-arg]
        else:
            selected_tools.append(tool_cls())  # type: ignore[call-arg]

    selected_tools.append(SubmitFinalResult())

    # H12/H13/H14 state (docs/G3_Harness_Plan.md):
    # - agent_ref lets _before_query mask/unmask retrieve_information depending on
    #   whether the data storage holds any document yet (Agent._tools is consulted at
    #   query time, so removing the tool removes it from the schema the model sees).
    # - storage_keys mirrors the non-internal data storage keys, refreshed on each
    #   tool result.
    # - call_sig_counts detects identical repeated tool calls (loop detection).
    # - retrieve_fail_streak counts consecutive failed retrieve_information calls.
    agent_ref: dict[str, Any] = {}
    storage_keys: set[str] = set()
    call_sig_counts: dict[tuple[str, str], int] = {}
    retrieve_fail_streak = {"n": 0}
    recent_tool_names: list[str] = []  # H13 v2: consecutive same-name streak
    tool_call_totals: dict[str, int] = {}  # H17: per-tool call cap per question

    # H17: per-tool call caps. A fine-tuned model can loop one tool 100+ times per
    # question; past the cap the tool is masked for the rest of the question so the
    # model must diversify or submit.
    TOOL_CALL_CAPS = {
        "web_search": 25,
        "edgar_search": 30,
        "parse_html_page": 25,
        "retrieve_information": 25,
        "price_history": 15,
        "calculator": 15,
    }

    # Agent loop stop behavior:
    #
    # The loop exits when:
    # - submit_final_result tool returns done=True -> break, no final_error
    # - max_time exceeded -> time limit triggers, final_error = MaxTimeExceeded
    # - query error re-raised by before_query -> caught by outer except, final_error set
    # - context window exceeded -> before_query truncates history, continues (not a stop)
    # - text-only response (no tool calls) -> continues (overridden below, default would stop)
    #
    # Answer extraction (default_determine_answer):
    # - On final_error (max_time, query error, etc): returns ""
    # - On clean exit: returns done tool output (submit_final_result)
    # - Fallback to LLM text: exists in default but is dead code here, because
    #   _should_stop=False means the only clean exit (no final_error) is the done tool break,
    #   and default_determine_answer finds the done record before reaching the text fallback.

    turn_counter = {"n": 0}
    # H6: tool_call.id -> recovery hint, recorded by _on_tool_result when a
    # parse_html_page / retrieve_information call fails; _before_query appends the
    # hint to the matching history ToolResult so the model sees it next turn.
    tool_error_hints: dict[str, str] = {}

    def _sanitize_local_tool_call_ids(history: list[InputItem]) -> None:
        """Remap tool call IDs to 9-char alphanumeric for local servers.

        llama.cpp chat templates (e.g. Mistral's) reject tool call IDs that are
        not exactly 9 alphanumeric chars, and LM Studio returns 32-char IDs, so the
        second request fails template rendering. Remap in place, consistently
        across RawResponse tool_calls and ToolResult, so provider-side validation
        (tool_call_id must match a preceding tool call) still passes. Only applied
        with CUSTOM_ENDPOINT — real providers require server-issued IDs unchanged.
        """
        if not os.environ.get("CUSTOM_ENDPOINT"):
            return
        mapping: dict[str, str] = {}

        def sanitize(old: str) -> str:
            if not old:
                return old
            if old not in mapping:
                clean = "".join(c for c in old if c.isalnum())
                mapping[old] = clean[:9] if len(clean) == 9 else hashlib.md5(old.encode()).hexdigest()[:9]
            return mapping[old]

        for item in history:
            if isinstance(item, RawResponse):
                # Responses API path: response is a list of items, one of which
                # is a ResponseFunctionToolCall carrying id/call_id.
                responses = item.response if isinstance(item.response, list) else [item.response]
                for resp in responses:
                    for attr in ("id", "call_id"):
                        old = getattr(resp, attr, None)
                        if isinstance(old, str) and old:
                            setattr(resp, attr, sanitize(old))
                    tool_calls = getattr(resp, "tool_calls", None)
                    if tool_calls:
                        for call in tool_calls:
                            if call.id:
                                call.id = sanitize(call.id)
            elif isinstance(item, ToolResult):
                item.tool_call.id = sanitize(item.tool_call.id)
                if item.tool_call.call_id:
                    item.tool_call.call_id = sanitize(item.tool_call.call_id)

    def _render_role(item: InputItem) -> str | None:
        # How LM Studio renders the item in the chat template when converting the
        # Responses-API input: developer/system -> system, TextInput -> user,
        # ToolResult (function_call_output) -> user, RawResponse (assistant
        # message / function_call) -> assistant.
        if isinstance(item, SystemInput):
            return "system"
        if isinstance(item, (TextInput, ToolResult)):
            return "user"
        if isinstance(item, RawResponse):
            return "assistant"
        return None

    def _enforce_alternation(history: list[InputItem]) -> list[InputItem]:
        """Merge consecutive history items that render as the same chat role.

        Mistral's chat template (via LM Studio) requires strict user/assistant
        alternation after the system message, so two RawResponses in a row
        (assistant, assistant), two TextInputs (user, user), or a TextInput right
        after a ToolResult (user, user) fail template rendering with a Jinja
        400 "roles must alternate". Merge them before sending. Only applied
        with CUSTOM_ENDPOINT — real providers accept any ordering.
        """
        if not os.environ.get("CUSTOM_ENDPOINT"):
            return history
        out: list[InputItem] = []
        for item in history:
            if out:
                last = out[-1]
                if _render_role(last) is not None and _render_role(last) == _render_role(item):
                    if isinstance(last, TextInput) and isinstance(item, TextInput):
                        last.text += "\n\n" + item.text
                        continue
                    if (
                        isinstance(last, ToolResult)
                        and isinstance(item, TextInput)
                        and isinstance(last.result, str)
                    ):
                        last.result += "\n\n" + item.text
                        continue
                    if isinstance(last, RawResponse) and isinstance(item, RawResponse):
                        a = last.response if isinstance(last.response, list) else [last.response]
                        b = item.response if isinstance(item.response, list) else [item.response]
                        last.response = a + b
                        continue
            out.append(item)
        return out

    def _before_query(history: list[InputItem], last_error: Exception | None) -> list[InputItem]:
        """Truncate on context window overflow, re-raise all other errors (stops the loop).

        Deadline nudge (harness patch, docs section 6): when few turns remain before
        max_turns, instruct the model to submit its best current answer now, so a
        looping model still produces a submittable answer instead of MaxTurnsExceeded.
        """
        # H6: surface recovery hints for failed parse_html_page / retrieve_information
        # calls into the history the model sees. Applied before _sanitize_local_tool_call_ids
        # so the hint lookup still uses the original tool call IDs.
        for item in history:
            if isinstance(item, ToolResult) and isinstance(item.result, str):
                hint = tool_error_hints.get(item.tool_call.id)
                if hint and hint not in item.result:
                    item.result += "\n\n" + hint
        _sanitize_local_tool_call_ids(history)
        history = _enforce_alternation(history)
        for item in history:
            if (
                isinstance(item, ToolResult)
                and isinstance(item.result, str)
                and len(item.result) > MAX_TOOL_RESULT_CHARS
            ):
                item.result = (
                    item.result[:MAX_TOOL_RESULT_CHARS]
                    + f"\n\n[... truncated {len(item.result) - MAX_TOOL_RESULT_CHARS} chars; "
                    "full output available in tool cache / data storage ...]"
                )
        turn_counter["n"] += 1
        nudges: list[str] = []

        # H12: mask retrieve_information while the data storage is empty. Schema-side
        # masking happens in _tool_filter; here we also drop it from Agent._tools so a
        # hallucinated call for it fails fast instead of executing.
        agent = agent_ref.get("agent")
        if agent is not None and not storage_keys:
            agent._tools.pop("retrieve_information", None)

        # H13: identical repeated tool calls will not change their result.
        repeated = [
            (name, n) for (name, _args), n in call_sig_counts.items() if n >= 3
        ]
        if repeated:
            desc = "; ".join(f"{name} x{n}" for name, n in repeated[:3])
            nudges.append(
                f"You have already called {desc} with the exact same arguments. Repeating a call "
                "with identical arguments returns the identical result — use the earlier result, "
                "call a different tool with different arguments, or call submit_final_result now."
            )
        # H13 v2: same tool called many times in a row (args may vary slightly) is a loop.
        if len(recent_tool_names) >= 4 and len(set(recent_tool_names[-4:])) == 1:
            streak_name = recent_tool_names[-1]
            nudges.append(
                f"You have called {streak_name} 4+ times in a row. Switch to a different tool "
                "(or use the results you already have), or call submit_final_result now with "
                "your best current answer."
            )

        # H17: per-tool call cap nudges + execution-side masking (schema-side in
        # _tool_filter). Once capped, the tool is disabled for the rest of the question.
        agent = agent_ref.get("agent")
        for tname, cap in TOOL_CALL_CAPS.items():
            if tool_call_totals.get(tname, 0) >= cap:
                if agent is not None:
                    agent._tools.pop(tname, None)
                nudges.append(
                    f"{tname} has been called {tool_call_totals[tname]} times (cap {cap}) and is "
                    "now disabled for the rest of this question. Use the results you already "
                    "have, call a different tool, or call submit_final_result now."
                )
                break

        # H14: after several failed retrieve_information calls, spell out the exit ramps.
        if retrieve_fail_streak["n"] >= 3:
            keys = sorted(storage_keys)
            keys_txt = ", ".join(keys[:20]) if keys else "(data storage is empty)"
            nudges.append(
                f"retrieve_information has failed {retrieve_fail_streak['n']} times in a row. "
                f"Available data storage keys: {keys_txt}. Use one of these keys exactly, "
                "call parse_html_page to store a new document, call a different tool, "
                "or call submit_final_result with your best current answer."
            )

        if parameters.max_turns:
            remaining = parameters.max_turns - turn_counter["n"]
            if 0 <= remaining <= 2:
                nudges.append(
                    f"Only {remaining} turn(s) left before the run ends. "
                    "You MUST call submit_final_result now with your best current answer; "
                    "do not call any other tool."
                )
                # H16: hard-enforce the deadline — with <=2 turns left, only
                # submit_final_result stays available (schema-side via _tool_filter,
                # execution-side here), so a looping model is forced to submit instead
                # of ending on MaxTurnsExceeded with an empty answer.
                agent = agent_ref.get("agent")
                if agent is not None:
                    for tname in list(agent._tools.keys()):
                        if tname != "submit_final_result":
                            agent._tools.pop(tname, None)
        if isinstance(last_error, MaxContextWindowExceededError):
            return truncate_oldest(history)
        # Local servers report context overflow as a plain 400 BadRequestError, not
        # MaxContextWindowExceededError; treat it the same — drop the oldest history
        # and let the run continue instead of dying. (Harness patch, docs section 6.)
        if last_error is not None and any(
            marker in str(last_error).lower() for marker in CONTEXT_OVERFLOW_MARKERS
        ):
            return truncate_oldest(history)
        if history and isinstance(history[-1], RawResponse):
            nudges.append(
                "Your last response produced no tool call. "
                "Call `submit_final_result` if you have a final result, "
                "otherwise continue with the next tool call."
            )
        # Local chat templates (llama.cpp/Mistral) reject consecutive same-role
        # messages and a user message directly after a tool result. So append at
        # most one nudge: as a user TextInput normally, but if the last history
        # item is a ToolResult, ride the nudge inside the tool result text instead.
        if nudges:
            nudge = "\n\n".join(nudges)
            if history and isinstance(history[-1], ToolResult) and isinstance(history[-1].result, str):
                history[-1].result += "\n\n" + nudge
            else:
                history.append(TextInput(text=nudge))
        # H3: proactively trim oversized history before the query, so the server
        # does not reject the prompt with a context-overflow 400.
        history = _trim_oversized_history(history)
        return default_before_query(history, last_error)

    def _determine_answer(state: dict, turns: list, final_error) -> str:
        """Default extraction, plus a fallback so a run that ends on an error
        (e.g. MaxTurnsExceeded) still submits its best available answer instead
        of "": a submit_final_result tool call from any turn, else the last
        non-empty assistant text. (Harness patch, docs section 6.)
        """
        answer = default_determine_answer(state, turns, final_error)
        if answer:
            return answer
        for turn in reversed(turns):
            if isinstance(turn, ErrorTurn):
                continue
            for rec in turn.tool_call_records:
                if rec.tool_output.done:
                    return rec.tool_output.output
        for turn in reversed(turns):
            if isinstance(turn, ErrorTurn) or turn.query_result is None:
                continue
            text = (turn.query_result.output_text or "").strip()
            if text:
                return text
        return ""

    def _on_tool_result(record: ToolCallRecord, state: dict) -> None:
        if record.error and record.error.type == "RetryExhaustedError":
            raise RetryExhaustedError(record.error.message)
        # H6: remember a recovery hint for failed calls of tools with guidance;
        # _before_query appends it to the matching history ToolResult next turn.
        hint = TOOL_ERROR_HINTS.get(record.tool_call.name)
        if hint and (record.error is not None or record.tool_output.error):
            tool_error_hints[record.tool_call.id] = hint
        # H12/H13/H14 bookkeeping.
        storage_keys.clear()
        storage_keys.update(k for k in state.keys() if not k.startswith("_"))
        try:
            args_sig = json.dumps(record.tool_call.parsed_args or {}, sort_keys=True, default=str)
        except Exception:
            args_sig = str(record.tool_call.args)
        call_sig_counts[(record.tool_call.name, args_sig)] = (
            call_sig_counts.get((record.tool_call.name, args_sig), 0) + 1
        )
        tool_call_totals[record.tool_call.name] = tool_call_totals.get(record.tool_call.name, 0) + 1
        failed = record.error is not None or bool(record.tool_output.error)
        if record.tool_call.name == "retrieve_information":
            retrieve_fail_streak["n"] = retrieve_fail_streak["n"] + 1 if failed else 0
        recent_tool_names.append(record.tool_call.name)
        del recent_tool_names[:-10]

    def _should_stop(turn_result: TurnResult) -> bool:
        """Never stop on text-only responses.

        The model library default stops on text-only responses (no tool calls), but the finance agent
        should keep looping until the model calls submit_final_result or a configured limit is hit.
        """
        return False

    def _tool_filter(turn_number: int, max_turns: int, tool_defs: list) -> list:
        """H12/H16/H17 dynamic tool masking.

        The request schema is built from Agent._tool_defs, so masking must happen
        here (TurnLimit.tool_filter), not by mutating Agent._tools.
        """
        def name_of(td) -> str:
            return getattr(getattr(td, "body", None), "name", "") or getattr(td, "name", "")

        # H16: last two turns -> only submit_final_result remains.
        if max_turns and turn_number >= max_turns - 2:
            return [td for td in tool_defs if name_of(td) == "submit_final_result"]
        out = []
        for td in tool_defs:
            n = name_of(td)
            # H12: no documents in storage yet -> retrieve_information can only fail.
            if n == "retrieve_information" and not storage_keys:
                continue
            # H17: per-tool call cap.
            if n in TOOL_CALL_CAPS and tool_call_totals.get(n, 0) >= TOOL_CALL_CAPS[n]:
                continue
            out.append(td)
        return out

    agent = Agent(
        llm=llm,
        tools=selected_tools,
        name="finance",
        log_dir=log_dir or Path("logs"),
        config=AgentConfig(
            turn_limit=TurnLimit(
                max_turns=parameters.max_turns,
                tool_filter=_tool_filter,
            ) if parameters.max_turns else None,
            time_limit=TimeLimit(max_seconds=parameters.max_time_seconds),
        ),
        hooks=AgentHooks(
            before_query=_before_query,
            should_stop=_should_stop,
            on_tool_result=_on_tool_result,
            determine_answer=_determine_answer,
        ),
    )
    agent_ref["agent"] = agent  # H12: _before_query masks tools via this reference
    return agent
