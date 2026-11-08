import pytest

from agy_provider import convert
from agy_provider.errors import AgyError


def chunk(parts=None, finish=None, usage=None, wrapped=True):
    candidate = {"content": {"role": "model", "parts": parts or []}}
    if finish:
        candidate["finishReason"] = finish
    payload = {"candidates": [candidate]}
    if usage:
        payload["usageMetadata"] = usage
    return {"response": payload} if wrapped else payload


def test_parse_sse_line():
    assert convert.parse_sse_line('data: {"a": 1}') == {"a": 1}
    assert convert.parse_sse_line("data: [DONE]") is None
    assert convert.parse_sse_line(": keep-alive") is None
    assert convert.parse_sse_line("data: not json") is None
    assert convert.parse_sse_line("") is None


def test_text_thought_calls_and_usage():
    collector = convert.ResponseCollector()
    collector.feed(chunk([{"text": "thinking...", "thought": True}]))
    collector.feed(chunk([{"text": "Hel"}], wrapped=False))
    collector.feed(
        [
            chunk([{"text": "lo"}]),
            chunk(
                [{"functionCall": {"name": "f", "args": {"a": 1}}}, {"functionCall": {"id": "x1", "name": "g"}}],
                finish="STOP",
                usage={"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 7, "totalTokenCount": 22},
            ),
        ]
    )
    result = collector.result()
    assert result.text == "Hello"
    assert result.reasoning == "thinking..."
    assert result.finish_reason == "STOP"
    first, second = result.tool_calls
    assert first.name == "f" and first.args == {"a": 1} and first.call_id.startswith("call_")
    assert second.call_id == "x1" and second.args == {}
    assert result.usage == {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22}


def test_usage_total_computed_when_missing():
    collector = convert.ResponseCollector()
    collector.feed(chunk([{"text": "x"}], usage={"promptTokenCount": 3, "candidatesTokenCount": 2}))
    assert collector.result().usage == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def test_prompt_feedback_block_reason():
    collector = convert.ResponseCollector()
    collector.feed({"response": {"promptFeedback": {"blockReason": "SAFETY"}}})
    assert collector.result().block_reason == "SAFETY"


def test_ensure_not_empty():
    convert.ensure_not_empty(convert.GenerationResult(text="hi"), "m")
    with pytest.raises(AgyError, match="安全"):
        convert.ensure_not_empty(convert.GenerationResult(block_reason="SAFETY"), "m")
    with pytest.raises(AgyError, match="輸出上限"):
        convert.ensure_not_empty(convert.GenerationResult(finish_reason="MAX_TOKENS"), "m")
    with pytest.raises(AgyError, match="空內容"):
        convert.ensure_not_empty(convert.GenerationResult(finish_reason="STOP"), "m")
    with pytest.raises(AgyError, match="空內容"):
        convert.ensure_not_empty(convert.GenerationResult(), "m")


def make_result():
    return convert.GenerationResult(
        text="answer",
        reasoning="why",
        tool_calls=[convert.ToolCall(call_id="c1", name="f", args={"a": 1})],
        usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    )


def test_build_host_response_items():
    response = convert.build_host_response(make_result(), {"item_schema_version": 7})
    assert response["item_schema_version"] == 7
    kinds = [item["item_type"] for item in response["output_items"]]
    assert kinds == ["ReasoningItem", "AssistantMessageItem", "FunctionCallItem"]
    assert response["output_items"][2]["tool_call"]["func_name"] == "f"
    assert response["usage"]["total_tokens"] == 3
    assert convert.extract_text(response) == "answer"


def test_build_host_response_legacy():
    response = convert.build_host_response(make_result(), {})
    assert response["content"] == "answer"
    assert response["reasoning_content"] == "why"
    assert response["tool_calls"] == [{"id": "c1", "function": {"name": "f", "arguments": {"a": 1}}}]
    assert convert.extract_text(response) == "answer"
