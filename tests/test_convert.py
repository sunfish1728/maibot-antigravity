import pytest

from agy_provider import convert
from agy_provider.constants import (
    ANTIGRAVITY_SYSTEM_INSTRUCTION,
    EMPTY_SCHEMA_PLACEHOLDER,
    SKIP_THOUGHT_SIGNATURE,
)
from agy_provider.errors import AgyError

OPTS = convert.BuildOptions(inject_identity=False)


def build(request, options=OPTS, project="proj-1"):
    return convert.build_request(request, project=project, options=options)


def user(text):
    return {"item_type": "UserMessageItem", "parts": [{"type": "text", "text": text}]}


# ---------------------------------------------------------------- context_items


def test_context_items_full_conversation():
    items = [
        {"item_type": "SystemMessageItem", "parts": [{"type": "text", "text": "be nice"}]},
        {
            "item_type": "UserMessageItem",
            "parts": [
                {"type": "text", "text": "look"},
                {"type": "image", "image_format": "jpg", "image_base64": "QUJD"},
            ],
        },
        {"item_type": "AssistantMessageItem", "parts": [{"type": "text", "text": "ok"}]},
        {"item_type": "FunctionCallItem", "tool_call": {"call_id": "c1", "func_name": "search", "args": '{"q": "x"}'}},
        {"item_type": "FunctionCallOutputItem", "call_id": "c1", "output": "result"},
        {"item_type": "ReasoningItem", "text_parts": ["ignored"]},
    ]
    built = build({"model": "gemini-2.5-flash", "context_items": items})
    inner = built.body["request"]
    assert inner["systemInstruction"]["parts"][0]["text"] == "be nice"
    contents = inner["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    assert contents[0]["parts"][1] == {"inlineData": {"mimeType": "image/jpeg", "data": "QUJD"}}
    # assistant text + function call merged into one model turn
    model_parts = contents[1]["parts"]
    assert model_parts[0] == {"text": "ok"}
    call = model_parts[1]
    assert call["functionCall"] == {"name": "search", "args": {"q": "x"}, "id": "c1"}
    assert call["thoughtSignature"] == SKIP_THOUGHT_SIGNATURE
    # output resolves the function name from the earlier call id
    resp = contents[2]["parts"][0]["functionResponse"]
    assert resp == {"name": "search", "response": {"output": "result"}, "id": "c1"}


def test_legacy_message_list():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "calling",
            "tool_calls": [
                {"id": "t1", "function": {"name": "a", "arguments": '{"x": 1}'}},
                {"id": "t2", "function": {"name": "b", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "out-a"},
        {"role": "tool", "tool_call_id": "t2", "content": {"k": "v"}},
    ]
    built = build({"model": "gemini-2.5-pro", "message_list": messages})
    inner = built.body["request"]
    assert inner["systemInstruction"]["parts"][0]["text"] == "sys"
    contents = inner["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    model_parts = contents[1]["parts"]
    assert model_parts[0] == {"text": "calling"}
    assert model_parts[1]["functionCall"]["args"] == {"x": 1}
    # only the first functionCall of a model turn carries the sentinel
    assert model_parts[1]["thoughtSignature"] == SKIP_THOUGHT_SIGNATURE
    assert "thoughtSignature" not in model_parts[2]
    responses = [p["functionResponse"] for p in contents[2]["parts"]]
    assert responses[0] == {"name": "a", "response": {"output": "out-a"}, "id": "t1"}
    assert responses[1] == {"name": "b", "response": {"k": "v"}, "id": "t2"}


def test_consecutive_roles_merge_and_sentinel_per_model_turn():
    messages = [
        {"role": "user", "content": "one"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "r"},
        {"role": "assistant", "tool_calls": [{"id": "2", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "2", "content": "r"},
    ]
    contents = build({"model": "gemini-2.5-flash", "message_list": messages}).body["request"]["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user", "model", "user"]
    assert contents[0]["parts"] == [{"text": "one"}, {"text": "two"}]
    for model_turn in (contents[1], contents[3]):
        assert model_turn["parts"][0]["thoughtSignature"] == SKIP_THOUGHT_SIGNATURE


def test_leading_model_turn_gets_continue_prefix():
    messages = [{"role": "assistant", "content": "hello"}, {"role": "user", "content": "hi"}]
    contents = build({"model": "gemini-2.5-flash", "message_list": messages}).body["request"]["contents"]
    assert contents[0] == {"role": "user", "parts": [{"text": "(continue)"}]}
    assert contents[1]["role"] == "model"


# ---------------------------------------------------------------- tools


SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "name": {"type": ["string", "null"], "default": "x"},
        "mode": {"const": "fast"},
        "count": {"type": "integer", "format": "int32"},
        "tags": {"type": "array", "items": {"type": "string", "format": "uri"}},
    },
    "required": ["name", "missing"],
}


def test_tool_declarations_and_schema_cleaning():
    request = {
        "model": "gemini-2.5-flash",
        "message_list": [{"role": "user", "content": "hi"}],
        "tool_options": [{"name": "lookup", "description": "Look it up", "parameters": SCHEMA}],
    }
    inner = build(request).body["request"]
    decl = inner["tools"][0]["functionDeclarations"][0]
    assert decl["name"] == "lookup"
    assert decl["description"] == "Look it up"
    params = decl["parameters"]
    assert "$schema" not in params and "additionalProperties" not in params
    props = params["properties"]
    assert props["name"] == {"type": "string", "nullable": True}
    assert props["mode"] == {"enum": ["fast"], "type": "string"}
    assert props["count"] == {"type": "integer", "format": "int32"}
    assert props["tags"] == {"type": "array", "items": {"type": "string"}}
    assert params["required"] == ["name"]
    assert "toolConfig" not in inner  # Gemini keeps the default mode


def test_claude_placeholder_and_validated_tool_config():
    request = {
        "model": "claude-sonnet-4-5",
        "message_list": [{"role": "user", "content": "hi"}],
        "tool_options": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
    }
    inner = build(request).body["request"]
    params = inner["tools"][0]["functionDeclarations"][0]["parameters"]
    assert params["type"] == "object"
    assert EMPTY_SCHEMA_PLACEHOLDER in params["properties"]
    assert params["required"] == [EMPTY_SCHEMA_PLACEHOLDER]
    assert inner["toolConfig"] == {"functionCallingConfig": {"mode": "VALIDATED"}}


def test_tool_name_sanitization_and_reverse_mapping():
    request = {
        "model": "gemini-2.5-flash",
        "message_list": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "my.tool", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "ok"},
        ],
        "tool_options": [{"name": "my.tool", "parameters": {"type": "object", "properties": {}}}],
    }
    built = build(request)
    inner = built.body["request"]
    assert inner["tools"][0]["functionDeclarations"][0]["name"] == "my_tool"
    assert built.tool_name_map == {"my_tool": "my.tool"}
    # history is renamed to the safe name too
    assert inner["contents"][1]["parts"][0]["functionCall"]["name"] == "my_tool"
    assert inner["contents"][2]["parts"][0]["functionResponse"]["name"] == "my_tool"

    collector = convert.ResponseCollector(built.tool_name_map)
    collector.feed({"candidates": [{"content": {"parts": [{"functionCall": {"name": "my_tool", "args": {}}}]}}]})
    assert collector.result().tool_calls[0].name == "my.tool"


def test_sanitize_leading_digit():
    assert convert._sanitize_tool_name("1abc") == "t_1abc"


# ---------------------------------------------------------------- thinking


def gen_config(model, *, level="auto", extra=None, max_tokens=None, budget=8192):
    request = {"model": model, "message_list": [{"role": "user", "content": "hi"}]}
    if extra is not None:
        request["extra_params"] = extra
    if max_tokens is not None:
        request["max_tokens"] = max_tokens
    options = convert.BuildOptions(thinking_level=level, claude_thinking_budget=budget, inject_identity=False)
    return build(request, options).body["request"].get("generationConfig", {})


def test_thinking_gemini3_level():
    cfg = gen_config("gemini-3-pro", level="high")
    assert cfg["thinkingConfig"] == {"includeThoughts": True, "thinkingLevel": "high"}
    off = gen_config("gemini-3-pro", level="off")
    assert off["thinkingConfig"] == {"includeThoughts": False, "thinkingLevel": "low"}


def test_thinking_fixed_tier_model():
    cfg = gen_config("gemini-3.8-flash-high", level="low")
    assert cfg["thinkingConfig"] == {"includeThoughts": True}


def test_thinking_gemini25_budget_map():
    cfg = gen_config("gemini-2.5-flash", level="medium")
    assert cfg["thinkingConfig"] == {"includeThoughts": True, "thinkingBudget": 8192}


def test_claude_thinking_budget_and_max_output():
    cfg = gen_config("claude-opus-4-thinking", max_tokens=4096, budget=10000)
    assert cfg["thinkingConfig"] == {"include_thoughts": True, "thinking_budget": 10000}
    assert cfg["maxOutputTokens"] == 64000


def test_claude_non_thinking_has_no_thinking_config():
    cfg = gen_config("claude-sonnet-4-5", level="high", max_tokens=1000)
    assert "thinkingConfig" not in cfg
    assert cfg["maxOutputTokens"] == 1000


def test_extra_params_override_thinking():
    cfg = gen_config("gemini-3-pro", level="low", extra={"thinking_level": "medium", "include_thoughts": False})
    assert cfg["thinkingConfig"] == {"includeThoughts": False, "thinkingLevel": "medium"}
    claude = gen_config("claude-opus-4-thinking", extra={"thinking_budget": 2000})
    assert claude["thinkingConfig"]["thinking_budget"] == 2000
    # model_info.extra_params are merged as well
    request = {
        "model_info": {"model_identifier": "gemini-2.5-flash", "extra_params": {"top_p": 0.5, "thinking_budget": 100}},
        "message_list": [{"role": "user", "content": "hi"}],
    }
    gc = build(request).body["request"]["generationConfig"]
    assert gc["topP"] == 0.5
    assert gc["thinkingConfig"] == {"includeThoughts": True, "thinkingBudget": 100}


# ---------------------------------------------------------------- body


def test_identity_prompt_injection_on_and_off():
    request = {
        "model": "gemini-2.5-flash",
        "message_list": [{"role": "system", "content": "persona"}, {"role": "user", "content": "hi"}],
    }
    on = build(request, convert.BuildOptions(inject_identity=True)).body["request"]["systemInstruction"]
    text = on["parts"][0]["text"]
    assert text.startswith(ANTIGRAVITY_SYSTEM_INSTRUCTION)
    assert text.endswith("persona")
    off = build(request, convert.BuildOptions(inject_identity=False)).body["request"]["systemInstruction"]
    assert off["parts"][0]["text"] == "persona"
    bare = build({"model": "gemini-2.5-flash", "message_list": [{"role": "user", "content": "hi"}]})
    assert "systemInstruction" not in bare.body["request"]


def test_wrapped_body_keys():
    built = build({"model_info": {"model_identifier": "gemini-2.5-flash"}, "context_items": [user("hi")]})
    body = built.body
    assert set(body) == {"project", "model", "request", "requestType", "userAgent", "requestId"}
    assert body["project"] == "proj-1"
    assert body["model"] == "gemini-2.5-flash" == built.model
    assert body["requestType"] == "agent"
    assert body["userAgent"] == "antigravity"
    assert body["requestId"].startswith("agent-")
    assert body["request"]["sessionId"]


def test_session_id_is_stable_per_conversation():
    opts = convert.BuildOptions(inject_identity=False, session_id="abc")
    a = build({"model": "gemini-2.5-flash", "context_items": [user("hi")]}, opts).body["request"]["sessionId"]
    b = build({"model": "gemini-2.5-flash", "context_items": [user("hi")]}, opts).body["request"]["sessionId"]
    assert a == b and a.startswith("abc-")


def test_response_format_json():
    request = {
        "model": "gemini-2.5-flash",
        "message_list": [{"role": "user", "content": "hi"}],
        "response_format": {"format_type": "json_schema", "schema": {"type": "object"}},
    }
    inner = build(request).body["request"]
    assert inner["generationConfig"]["responseMimeType"] == "application/json"
    assert "JSON Schema" in inner["systemInstruction"]["parts"][0]["text"]
    request["model"] = "claude-sonnet-4-5"
    claude_inner = build(request).body["request"]
    assert "responseMimeType" not in claude_inner.get("generationConfig", {})


def test_errors_no_model_and_no_user_messages():
    with pytest.raises(AgyError):
        build({"message_list": [{"role": "user", "content": "hi"}]})
    with pytest.raises(AgyError):
        build({"model": "gemini-2.5-flash", "message_list": [{"role": "system", "content": "only system"}]})
