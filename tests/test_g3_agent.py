import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from model_library.agent.metadata import SerializableException, ToolCallRecord
from model_library.agent.tool import ToolOutput
from model_library.base import LLM, LLMConfig
from model_library.base.input import RawResponse, SystemInput, TextInput, ToolCall, ToolResult

from finance_agent.get_agent import (
    TRIMMED_TOOL_RESULT_CHARS,
    TRUNCATED_MARKER,
    Parameters,
    get_agent,
)


def registry_model(model_name: str, config: LLMConfig) -> LLM:
    llm = MagicMock(spec=LLM)
    llm.model_name = model_name
    llm.prompt_caching = config.prompt_caching
    return llm


def make_agent(max_turns: int | None = None):
    parameters = Parameters(
        model_name="anthropic/model",
        max_turns=max_turns,
        tools=["calculator"],
        llm_config=LLMConfig(),
    )
    with patch("finance_agent.get_agent.get_registry_model", registry_model):
        return get_agent(parameters)


def make_tool_result(call_id: str, name: str, result: str) -> ToolResult:
    return ToolResult(
        tool_call=ToolCall(id=call_id, name=name, args={}),
        result=result,
    )


def make_error_record(call_id: str, name: str, message: str) -> ToolCallRecord:
    return ToolCallRecord(
        tool_call=ToolCall(id=call_id, name=name, args={}),
        tool_output=ToolOutput(output=message, error=message),
        duration_seconds=0.1,
        error=SerializableException(type="Exception", message=message),
    )


class H3ContextTrimTest(unittest.TestCase):
    def test_trims_oldest_results_keeps_two_most_recent_full(self) -> None:
        # window 2000 -> trim threshold 0.9*2000 = 1800 tokens = 7200 chars
        agent = make_agent()
        history: list = [
            SystemInput(text="sys"),
            make_tool_result("c1", "edgar_search", "a" * 6000),
            make_tool_result("c2", "parse_html_page", "b" * 6000),
            make_tool_result("c3", "retrieve_information", "c" * 6000),
        ]
        with patch.dict(os.environ, {"CUSTOM_CONTEXT_WINDOW": "2000"}):
            out = agent._hooks.before_query(history, None)
        self.assertEqual(out[1].result, "a" * TRIMMED_TOOL_RESULT_CHARS + f"\n\n{TRUNCATED_MARKER}")
        self.assertEqual(out[2].result, "b" * 6000)
        self.assertEqual(out[3].result, "c" * 6000)

    def test_no_trim_below_threshold(self) -> None:
        agent = make_agent()
        history: list = [
            SystemInput(text="sys"),
            make_tool_result("c1", "edgar_search", "a" * 1000),
            make_tool_result("c2", "parse_html_page", "b" * 1000),
        ]
        with patch.dict(os.environ, {"CUSTOM_CONTEXT_WINDOW": "40960"}):
            out = agent._hooks.before_query(history, None)
        self.assertEqual(out[1].result, "a" * 1000)
        self.assertEqual(out[2].result, "b" * 1000)
        self.assertNotIn(TRUNCATED_MARKER, out[1].result)

    def test_raw_response_content_counts_toward_estimate(self) -> None:
        # RawResponse text (8000 chars) plus three tool results: over threshold only
        # when the RawResponse content is counted.
        agent = make_agent()
        raw = RawResponse(
            response=SimpleNamespace(output_text="x" * 8000, reasoning=None, tool_calls=None)
        )
        history: list = [
            SystemInput(text="sys"),
            raw,
            make_tool_result("c1", "edgar_search", "a" * 6000),
            make_tool_result("c2", "parse_html_page", "b" * 100),
            make_tool_result("c3", "retrieve_information", "c" * 100),
        ]
        with patch.dict(os.environ, {"CUSTOM_CONTEXT_WINDOW": "2000"}):
            out = agent._hooks.before_query(history, None)
        self.assertEqual(out[2].result, "a" * TRIMMED_TOOL_RESULT_CHARS + f"\n\n{TRUNCATED_MARKER}")
        self.assertEqual(out[3].result, "b" * 100)
        self.assertEqual(out[4].result, "c" * 100)

    def test_default_context_window_used_when_env_unset(self) -> None:
        agent = make_agent()
        history: list = [SystemInput(text="sys"), make_tool_result("c1", "edgar_search", "a" * 5000)]
        env = {k: v for k, v in os.environ.items() if k != "CUSTOM_CONTEXT_WINDOW"}
        with patch.dict(os.environ, env, clear=True):
            out = agent._hooks.before_query(history, None)
        self.assertEqual(out[1].result, "a" * 5000)


class H5FinalTurnNudgeTest(unittest.TestCase):
    def test_strong_submit_message_at_two_turns_remaining(self) -> None:
        agent = make_agent(max_turns=4)
        history: list = [TextInput(text="question")]
        # turn 1 -> remaining 3: no nudge yet
        out = agent._hooks.before_query(history, None)
        self.assertEqual(len(out), 1)
        # turn 2 -> remaining 2: forced-submit nudge
        out = agent._hooks.before_query(out, None)
        self.assertIsInstance(out[-1], TextInput)
        self.assertIn(
            "You MUST call submit_final_result now with your best current answer; "
            "do not call any other tool.",
            out[-1].text,
        )

    def test_no_nudge_when_many_turns_remain(self) -> None:
        agent = make_agent(max_turns=10)
        history: list = [TextInput(text="question")]
        out = agent._hooks.before_query(history, None)
        self.assertEqual(len(out), 1)
        self.assertNotIn("submit_final_result", out[-1].text)


class H6ErrorRecoveryHintTest(unittest.TestCase):
    def test_parse_html_page_error_gets_url_hint(self) -> None:
        agent = make_agent()
        record = make_error_record("c1", "parse_html_page", "HTTP 404: not found")
        agent._hooks.on_tool_result(record, {})
        history: list = [SystemInput(text="sys"), make_tool_result("c1", "parse_html_page", "HTTP 404: not found")]
        out = agent._hooks.before_query(history, None)
        self.assertIn("Use only URLs returned by edgar_search/web_search.", out[1].result)

    def test_retrieve_information_error_gets_key_hint(self) -> None:
        agent = make_agent()
        record = make_error_record("c2", "retrieve_information", "must include at least one key")
        agent._hooks.on_tool_result(record, {})
        history: list = [SystemInput(text="sys"), make_tool_result("c2", "retrieve_information", "must include at least one key")]
        out = agent._hooks.before_query(history, None)
        self.assertIn("Use a {{key}} from the data storage keys listed above.", out[1].result)

    def test_successful_tool_result_gets_no_hint(self) -> None:
        agent = make_agent()
        record = ToolCallRecord(
            tool_call=ToolCall(id="c3", name="parse_html_page", args={}),
            tool_output=ToolOutput(output="page content"),
            duration_seconds=0.1,
        )
        agent._hooks.on_tool_result(record, {})
        history: list = [SystemInput(text="sys"), make_tool_result("c3", "parse_html_page", "page content")]
        out = agent._hooks.before_query(history, None)
        self.assertEqual(out[1].result, "page content")

    def test_hint_not_duplicated_on_repeated_before_query(self) -> None:
        agent = make_agent()
        record = make_error_record("c4", "parse_html_page", "HTTP 404: not found")
        agent._hooks.on_tool_result(record, {})
        history: list = [SystemInput(text="sys"), make_tool_result("c4", "parse_html_page", "HTTP 404: not found")]
        out = agent._hooks.before_query(history, None)
        out = agent._hooks.before_query(out, None)
        self.assertEqual(out[1].result.count("Use only URLs returned by edgar_search/web_search."), 1)


if __name__ == "__main__":
    unittest.main()
