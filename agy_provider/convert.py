"""MaiBot LLM Provider 請求 ⇄ Antigravity（Gemini generateContent 格式）轉換。

不連網、不讀寫檔案，方便單元測試。
Claude 模型經 Antigravity 時同樣使用 Gemini 格式，只是工具與思考設定略有不同。
"""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from dataclasses import dataclass, field
from typing import Any

from .constants import (
    ANTIGRAVITY_SYSTEM_INSTRUCTION,
    CLAUDE_THINKING_MAX_OUTPUT_TOKENS,
    EMPTY_SCHEMA_PLACEHOLDER,
    SKIP_THOUGHT_SIGNATURE,
)
from .errors import AgyError

THINKING_LEVELS = ("low", "medium", "high")


# --------------------------------------------------------------------------------------
# 模型判斷
# --------------------------------------------------------------------------------------


def is_claude(model: str) -> bool:
    return "claude" in (model or "").lower()


def is_claude_thinking(model: str) -> bool:
    lowered = (model or "").lower()
    return "claude" in lowered and "thinking" in lowered


def is_gemini3(model: str) -> bool:
    lowered = (model or "").lower()
    return lowered.startswith("gemini-3")


def model_has_fixed_tier(model: str) -> bool:
    """像 gemini-3.8-flash-high 這種 ID 本身已帶思考等級，不再另外指定。"""

    lowered = (model or "").lower()
    return any(lowered.endswith(f"-{level}") for level in THINKING_LEVELS)


# --------------------------------------------------------------------------------------
# 中介表示：把 MaiBot 的兩種訊息格式統一成同一種
# --------------------------------------------------------------------------------------


@dataclass
class Turn:
    role: str  # "user" | "model"
    parts: list[dict[str, Any]] = field(default_factory=list)


def _part_text(part: dict[str, Any]) -> str | None:
    kind = part.get("type")
    if kind in ("text", "input_text", "output_text") and isinstance(part.get("text"), str):
        return part["text"]
    if kind == "refusal" and isinstance(part.get("refusal"), str):
        return part["refusal"]
    return None


def _image_inline(part: dict[str, Any]) -> dict[str, Any] | None:
    if part.get("type") not in ("image", "image_url", "input_image"):
        return None
    fmt = str(part.get("image_format") or "png").lower()
    data = part.get("image_base64")
    if not (isinstance(data, str) and data):
        image_url = part.get("image_url")
        if isinstance(image_url, dict):
            image_url = image_url.get("url")
        if not (isinstance(image_url, str) and image_url.startswith("data:")):
            return None
        header, _, data = image_url.partition(",")
        fmt = header.split("/")[-1].split(";")[0] or "png"
    if fmt == "jpg":
        fmt = "jpeg"
    return {"inlineData": {"mimeType": f"image/{fmt}", "data": data}}


def _image_url_placeholder(part: dict[str, Any]) -> dict[str, Any] | None:
    """非 data URL 的圖片無法直接送出：留下文字標記，不要讓圖片無聲消失。"""

    if part.get("type") not in ("image", "image_url", "input_image"):
        return None
    image_url = part.get("image_url")
    if isinstance(image_url, dict):
        image_url = image_url.get("url")
    if isinstance(image_url, str) and image_url and not image_url.startswith("data:"):
        return {"text": f"[圖片無法傳給模型：{image_url[:200]}]"}
    return None


def _parts_to_gemini(parts: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if isinstance(parts, str):
        return [{"text": parts}] if parts else []
    if not isinstance(parts, list):
        return result
    for part in parts:
        if isinstance(part, str):
            if part:
                result.append({"text": part})
            continue
        if not isinstance(part, dict):
            continue
        text = _part_text(part)
        if text is not None:
            if text:
                result.append({"text": text})
            continue
        image = _image_inline(part) or _image_url_placeholder(part)
        if image is not None:
            result.append(image)
    return result


def _text_of(parts: list[dict[str, Any]]) -> str:
    return "".join(str(part.get("text") or "") for part in parts if "text" in part)


def _parse_args(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except ValueError:
            return {"input": value}
        return parsed if isinstance(parsed, dict) else {"input": parsed}
    return {}


def _function_response_part(name: str, call_id: str, output: Any) -> dict[str, Any]:
    if isinstance(output, dict):
        response = output
    else:
        text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
        response = {"output": text or "(no output)"}
    payload: dict[str, Any] = {"name": name or "unknown_tool", "response": response}
    if call_id:
        payload["id"] = call_id
    return {"functionResponse": payload}


def _function_call_part(name: str, call_id: str, args: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": name, "args": args}
    if call_id:
        payload["id"] = call_id
    return {"functionCall": payload}


def collect_from_context_items(items: list[Any]) -> tuple[list[str], list[Turn]]:
    system: list[str] = []
    turns: list[Turn] = []
    call_names: dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = item.get("item_type")
        if kind == "SystemMessageItem":
            text = _text_of(_parts_to_gemini(item.get("parts")))
            if text.strip():
                system.append(text)
        elif kind == "UserMessageItem":
            parts = _parts_to_gemini(item.get("parts"))
            if parts:
                turns.append(Turn("user", parts))
        elif kind == "AssistantMessageItem":
            parts = [p for p in _parts_to_gemini(item.get("parts")) if "text" in p]
            if parts:
                turns.append(Turn("model", parts))
        elif kind == "FunctionCallItem":
            call = item.get("tool_call") if isinstance(item.get("tool_call"), dict) else {}
            name = str(call.get("func_name") or call.get("name") or "")
            if not name:
                continue
            call_id = str(call.get("call_id") or "")
            if call_id:
                call_names[call_id] = name
            turns.append(Turn("model", [_function_call_part(name, call_id, _parse_args(call.get("args")))]))
        elif kind == "FunctionCallOutputItem":
            call_id = str(item.get("call_id") or "")
            name = str(item.get("func_name") or item.get("name") or call_names.get(call_id, ""))
            turns.append(Turn("user", [_function_response_part(name, call_id, item.get("output"))]))
        # ReasoningItem 等其他項目一律不送回（Q16：不回傳過去的 thinking）
    return system, turns


def collect_from_messages(messages: list[Any]) -> tuple[list[str], list[Turn]]:
    system: list[str] = []
    turns: list[Turn] = []
    call_names: dict[str, str] = {}
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user").lower()
        parts = _parts_to_gemini(message.get("content"))
        if role == "system":
            text = _text_of(parts)
            if text.strip():
                system.append(text)
        elif role == "tool":
            call_id = str(message.get("tool_call_id") or message.get("call_id") or "")
            name = str(message.get("name") or call_names.get(call_id, ""))
            content = message.get("content")
            output = _text_of(parts) if not isinstance(content, (str, dict)) else content
            turns.append(Turn("user", [_function_response_part(name, call_id, output)]))
        elif role == "assistant":
            model_parts = [p for p in parts if "text" in p]
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") if isinstance(call.get("function"), dict) else call
                name = str(function.get("name") or "")
                if not name:
                    continue
                call_id = str(call.get("id") or call.get("call_id") or "")
                if call_id:
                    call_names[call_id] = name
                model_parts.append(_function_call_part(name, call_id, _parse_args(function.get("arguments"))))
            if model_parts:
                turns.append(Turn("model", model_parts))
        elif parts:
            turns.append(Turn("user", parts))
    return system, turns


def merge_turns(turns: list[Turn]) -> list[dict[str, Any]]:
    """合併連續同角色的回合，並替每個 model 回合的第一個 functionCall 補上略過簽章。

    Gemini 3 要求歷史中的 functionCall 帶 thoughtSignature；MaiBot 不保存簽章，
    因此使用官方提供的略過值。並行呼叫只有第一個需要簽章。
    """

    contents: list[dict[str, Any]] = []
    for turn in turns:
        if not turn.parts:
            continue
        if contents and contents[-1]["role"] == turn.role:
            contents[-1]["parts"].extend(copy.deepcopy(turn.parts))
        else:
            contents.append({"role": turn.role, "parts": copy.deepcopy(turn.parts)})
    for content in contents:
        if content["role"] != "model":
            continue
        for part in content["parts"]:
            if "functionCall" in part:
                part.setdefault("thoughtSignature", SKIP_THOUGHT_SIGNATURE)
                break
    if contents and contents[0]["role"] == "model":
        # Gemini 要求對話以 user 開頭
        contents.insert(0, {"role": "user", "parts": [{"text": "(continue)"}]})
    return contents


# --------------------------------------------------------------------------------------
# 工具定義
# --------------------------------------------------------------------------------------

_SCHEMA_DROP_KEYS = {
    "$schema",
    "$id",
    "$ref",
    "$defs",
    "$comment",
    "definitions",
    "additionalProperties",
    "patternProperties",
    "unevaluatedProperties",
    "propertyNames",
    "dependentRequired",
    "dependentSchemas",
    "examples",
    "default",
    "title",
    "readOnly",
    "writeOnly",
    "deprecated",
    "contentEncoding",
    "contentMediaType",
    "if",
    "then",
    "else",
    "not",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minContains",
    "maxContains",
    "uniqueItems",
    "strict",
}
_ALLOWED_FORMATS = {"enum", "date-time", "int32", "int64", "float", "double"}


_MAX_REF_DEPTH = 8


def _resolve_ref(ref: str, defs: dict[str, Any]) -> Any:
    for prefix in ("#/$defs/", "#/definitions/"):
        if ref.startswith(prefix):
            return defs.get(ref[len(prefix):])
    return None


def clean_schema(schema: Any, _defs: dict[str, Any] | None = None, _depth: int = 0) -> Any:
    """把 JSON Schema 收斂成 Gemini 接受的 OpenAPI 子集。

    本地 $ref（#/$defs/...、#/definitions/...）會先展開；循環或過深的引用改成一般 object。
    """

    if isinstance(schema, list):
        return [clean_schema(item, _defs, _depth) for item in schema]
    if not isinstance(schema, dict):
        return schema
    defs = dict(_defs or {})
    for key in ("$defs", "definitions"):
        if isinstance(schema.get(key), dict):
            defs.update(schema[key])
    ref = schema.get("$ref")
    if isinstance(ref, str):
        target = _resolve_ref(ref, defs)
        if isinstance(target, dict) and _depth < _MAX_REF_DEPTH:
            merged = {**target, **{k: v for k, v in schema.items() if k != "$ref"}}
            return clean_schema(merged, defs, _depth + 1)
        fallback: dict[str, Any] = {"type": "object"}
        if isinstance(schema.get("description"), str):
            fallback["description"] = schema["description"]
        return fallback
    result: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _SCHEMA_DROP_KEYS:
            continue
        if key == "const":
            result["enum"] = [value]
            continue
        if key == "format" and value not in _ALLOWED_FORMATS:
            continue
        if key == "type" and isinstance(value, list):
            types = [t for t in value if t != "null"]
            result["type"] = types[0] if types else "string"
            if "null" in value:
                result["nullable"] = True
            continue
        if key == "properties" and isinstance(value, dict):
            result["properties"] = {name: clean_schema(sub, defs, _depth) for name, sub in value.items()}
            continue
        if key in ("items", "anyOf", "oneOf", "allOf"):
            cleaned = clean_schema(value, defs, _depth)
            result["anyOf" if key == "oneOf" else key] = cleaned
            continue
        result[key] = value
    if isinstance(result.get("enum"), list):
        values = result["enum"]
        if all(isinstance(v, str) for v in values):
            result.setdefault("type", "string")
        else:
            # Gemini 只接受字串 enum；非字串選項改寫進說明，保留原型別讓工具收到正確型別
            result.pop("enum")
            allowed = "、".join(json.dumps(v, ensure_ascii=False) for v in values)
            description = str(result.get("description") or "")
            result["description"] = f"{description}（可用值：{allowed}）" if description else f"可用值：{allowed}"
            if "type" not in result and values:
                first = values[0]
                result["type"] = (
                    "boolean" if isinstance(first, bool)
                    else "integer" if isinstance(first, int)
                    else "number" if isinstance(first, float)
                    else "string"
                )
    if isinstance(result.get("required"), list):
        props = result.get("properties") if isinstance(result.get("properties"), dict) else {}
        result["required"] = [name for name in result["required"] if name in props]
        if not result["required"]:
            result.pop("required")
    return result


def _ensure_object_schema(schema: Any, *, claude: bool) -> dict[str, Any]:
    cleaned = clean_schema(schema) if isinstance(schema, dict) else {}
    if not isinstance(cleaned, dict):
        cleaned = {}
    cleaned["type"] = "object"
    props = cleaned.get("properties")
    if not isinstance(props, dict):
        props = {}
        cleaned["properties"] = props
    if claude and not props:
        # Claude VALIDATED 模式要求至少一個屬性
        props[EMPTY_SCHEMA_PLACEHOLDER] = {"type": "boolean", "description": "Placeholder. Always pass true."}
        cleaned["required"] = [EMPTY_SCHEMA_PLACEHOLDER]
    return cleaned


def _sanitize_tool_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in name)
    if not cleaned or not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cleaned = f"t_{cleaned}"
    return cleaned[:64]


def _unique_name(base: str, used: set[str]) -> str:
    if base not in used:
        return base
    index = 2
    while True:
        suffix = f"_{index}"
        candidate = base[: 64 - len(suffix)] + suffix
        if candidate not in used:
            return candidate
        index += 1


def build_tools(tool_options: Any, *, claude: bool) -> tuple[list[dict[str, Any]], dict[str, str], set[str]]:
    """回傳 (tools, 安全名稱→原始名稱, 加了佔位參數的安全名稱)。"""

    declarations: list[dict[str, Any]] = []
    name_map: dict[str, str] = {}
    placeholder_tools: set[str] = set()
    if not isinstance(tool_options, list):
        return [], name_map, placeholder_tools
    for option in tool_options:
        if not isinstance(option, dict):
            continue
        function = option.get("function") if isinstance(option.get("function"), dict) else option
        original = str(function.get("name") or "").strip()
        if not original or original in name_map.values():
            continue
        # 正規化後撞名（例如 a.b 與 a_b）時加上序號，確保雙向對照唯一
        safe = _unique_name(_sanitize_tool_name(original), set(name_map))
        name_map[safe] = original
        schema = function.get("parameters")
        if schema is None:
            schema = function.get("input_schema") or function.get("parameters_schema")
        parameters = _ensure_object_schema(schema, claude=claude)
        if EMPTY_SCHEMA_PLACEHOLDER in parameters.get("properties", {}) and not (
            isinstance(schema, dict) and EMPTY_SCHEMA_PLACEHOLDER in (schema.get("properties") or {})
        ):
            placeholder_tools.add(safe)
        declarations.append(
            {
                "name": safe,
                "description": str(function.get("description") or ""),
                "parameters": parameters,
            }
        )
    if not declarations:
        return [], name_map, placeholder_tools
    return [{"functionDeclarations": declarations}], name_map, placeholder_tools


def _rename_history_tools(contents: list[dict[str, Any]], name_map: dict[str, str]) -> None:
    reverse = {original: safe for safe, original in name_map.items()}
    for content in contents:
        for part in content["parts"]:
            for key in ("functionCall", "functionResponse"):
                payload = part.get(key)
                if isinstance(payload, dict) and payload.get("name") in reverse:
                    payload["name"] = reverse[payload["name"]]
                elif isinstance(payload, dict) and payload.get("name"):
                    payload["name"] = _sanitize_tool_name(str(payload["name"]))


# --------------------------------------------------------------------------------------
# 請求本體
# --------------------------------------------------------------------------------------


@dataclass
class BuildOptions:
    thinking_level: str = "auto"
    claude_thinking_budget: int = 8192
    inject_identity: bool = True
    session_id: str = ""


@dataclass
class BuiltRequest:
    body: dict[str, Any]
    model: str
    tool_name_map: dict[str, str]
    placeholder_tools: set[str] = field(default_factory=set)


def _extra_params(request: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    model_info = request.get("model_info") if isinstance(request.get("model_info"), dict) else {}
    for source in (model_info.get("extra_params"), request.get("extra_params")):
        if isinstance(source, dict):
            merged.update(source)
    return merged


def resolve_model(request: dict[str, Any]) -> str:
    model_info = request.get("model_info") if isinstance(request.get("model_info"), dict) else {}
    model = str(model_info.get("model_identifier") or request.get("model") or "").strip()
    if not model:
        raise AgyError("沒有指定模型：請在 model_config.toml 的模型條目填寫 model_identifier（可用 /agy models 查看）。")
    return model


def _thinking_config(model: str, level: str, extra: dict[str, Any], claude_budget: int) -> dict[str, Any] | None:
    level = str(extra.get("thinking_level") or level or "auto").strip().lower()
    include = extra.get("include_thoughts")
    include_thoughts = True if include is None else bool(include)
    budget_raw = extra.get("thinking_budget")

    if is_claude(model):
        if not is_claude_thinking(model):
            return None
        budget = int(budget_raw) if isinstance(budget_raw, (int, float)) and budget_raw > 0 else claude_budget
        return {"include_thoughts": include_thoughts, "thinking_budget": budget}

    if model_has_fixed_tier(model):
        return {"includeThoughts": include_thoughts}
    if isinstance(budget_raw, (int, float)) and not is_gemini3(model):
        return {"includeThoughts": include_thoughts, "thinkingBudget": int(budget_raw)}
    if level == "auto":
        return {"includeThoughts": include_thoughts}
    if is_gemini3(model):
        # Gemini 3 以 thinkingLevel 控制；off 時用最低等級
        return {"includeThoughts": include_thoughts and level != "off", "thinkingLevel": "low" if level == "off" else level}
    budget_map = {"off": 0, "low": 2048, "medium": 8192, "high": 24576}
    return {"includeThoughts": include_thoughts and level != "off", "thinkingBudget": budget_map.get(level, 8192)}


def conversation_seed(system: list[str], contents: list[dict[str, Any]]) -> str:
    first_user = ""
    for content in contents:
        if content["role"] == "user":
            first_user = _text_of(content["parts"])
            if first_user:
                break
    seed = ((system[0] if system else "")[:400] + "\n" + first_user[:400]).encode("utf-8")
    return hashlib.sha256(seed).hexdigest()[:16]


def build_request(request: dict[str, Any], *, project: str, options: BuildOptions) -> BuiltRequest:
    model = resolve_model(request)
    claude = is_claude(model)
    extra = _extra_params(request)

    if isinstance(request.get("context_items"), list):
        system, turns = collect_from_context_items(request["context_items"])
    else:
        messages = request.get("message_list") or request.get("messages") or []
        system, turns = collect_from_messages(messages if isinstance(messages, list) else [])
    contents = merge_turns(turns)
    if not contents:
        raise AgyError("請求裡沒有任何使用者訊息，無法呼叫模型。")

    tools, name_map, placeholder_tools = build_tools(request.get("tool_options"), claude=claude)
    _rename_history_tools(contents, name_map)

    response_format = request.get("response_format")
    wants_json = isinstance(response_format, dict) and str(
        response_format.get("format_type") or response_format.get("type") or ""
    ).lower() in ("json_schema", "json_object", "json")
    if wants_json and isinstance(response_format, dict) and isinstance(response_format.get("schema"), dict):
        system.append(
            "請只輸出符合下列 JSON Schema 的 JSON，不要加任何說明或 Markdown：\n"
            + json.dumps(response_format["schema"], ensure_ascii=False)
        )

    system_text = "\n\n".join(system)
    if options.inject_identity:
        system_text = ANTIGRAVITY_SYSTEM_INSTRUCTION + ("\n" + system_text if system_text else "")

    inner: dict[str, Any] = {"contents": contents}
    if system_text:
        inner["systemInstruction"] = {"role": "user", "parts": [{"text": system_text}]}
    if tools:
        inner["tools"] = tools
        if claude:
            inner["toolConfig"] = {"functionCallingConfig": {"mode": "VALIDATED"}}

    generation: dict[str, Any] = {}
    temperature = request.get("temperature")
    if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
        generation["temperature"] = float(temperature)
    max_tokens = request.get("max_tokens")
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens > 0:
        generation["maxOutputTokens"] = max_tokens
    for src, dst in (("top_p", "topP"), ("top_k", "topK")):
        if isinstance(extra.get(src), (int, float)):
            generation[dst] = extra[src]
    if wants_json and not claude:
        generation["responseMimeType"] = "application/json"
    thinking = _thinking_config(model, options.thinking_level, extra, options.claude_thinking_budget)
    if thinking:
        generation["thinkingConfig"] = thinking
        budget = thinking.get("thinking_budget")
        if isinstance(budget, int) and generation.get("maxOutputTokens", 0) <= budget:
            generation["maxOutputTokens"] = CLAUDE_THINKING_MAX_OUTPUT_TOKENS
    if generation:
        inner["generationConfig"] = generation

    seed = conversation_seed(system, contents)
    inner["sessionId"] = f"{options.session_id}-{seed}" if options.session_id else seed

    body = {
        "project": project,
        "model": model,
        "request": inner,
        "requestType": "agent",
        "userAgent": "antigravity",
        "requestId": f"agent-{uuid.uuid4()}",
    }
    return BuiltRequest(body=body, model=model, tool_name_map=name_map, placeholder_tools=placeholder_tools)


# --------------------------------------------------------------------------------------
# 回應解析
# --------------------------------------------------------------------------------------


@dataclass
class ToolCall:
    call_id: str
    name: str
    args: dict[str, Any]


@dataclass
class GenerationResult:
    text: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str = ""
    block_reason: str = ""


class ResponseCollector:
    """逐塊累積 SSE 事件（或一次性的 JSON 回應）。"""

    def __init__(self, tool_name_map: dict[str, str] | None = None, placeholder_tools: set[str] | None = None) -> None:
        self._text: list[str] = []
        self._reasoning: list[str] = []
        self._calls: list[ToolCall] = []
        self._usage: dict[str, Any] = {}
        self._finish = ""
        self._block = ""
        self._name_map = tool_name_map or {}
        self._placeholder_tools = placeholder_tools or set()

    def feed(self, chunk: Any) -> None:
        if isinstance(chunk, list):
            for item in chunk:
                self.feed(item)
            return
        if not isinstance(chunk, dict):
            return
        payload = chunk.get("response") if isinstance(chunk.get("response"), dict) else chunk
        usage = payload.get("usageMetadata")
        if isinstance(usage, dict):
            self._usage = usage
        feedback = payload.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            self._block = str(feedback["blockReason"])
        for candidate in payload.get("candidates") or []:
            if not isinstance(candidate, dict):
                continue
            if candidate.get("finishReason"):
                self._finish = str(candidate["finishReason"])
            content = candidate.get("content") if isinstance(candidate.get("content"), dict) else {}
            for part in content.get("parts") or []:
                if not isinstance(part, dict):
                    continue
                call = part.get("functionCall")
                if isinstance(call, dict) and call.get("name"):
                    name = str(call["name"])
                    args = _parse_args(call.get("args"))
                    if name in self._placeholder_tools:
                        # 移除為了 Claude VALIDATED 模式而合成的佔位參數
                        args.pop(EMPTY_SCHEMA_PLACEHOLDER, None)
                    self._calls.append(
                        ToolCall(
                            call_id=str(call.get("id") or f"call_{uuid.uuid4().hex[:24]}"),
                            name=self._name_map.get(name, name),
                            args=args,
                        )
                    )
                    continue
                text = part.get("text")
                if not isinstance(text, str):
                    continue
                if part.get("thought"):
                    self._reasoning.append(text)
                else:
                    self._text.append(text)

    def result(self) -> GenerationResult:
        usage = self._usage
        prompt = int(usage.get("promptTokenCount") or 0)
        completion = int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)
        total = int(usage.get("totalTokenCount") or prompt + completion)
        return GenerationResult(
            text="".join(self._text),
            reasoning="".join(self._reasoning),
            tool_calls=list(self._calls),
            usage={"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total},
            finish_reason=self._finish,
            block_reason=self._block,
        )


def parse_sse_line(line: str) -> Any | None:
    line = line.strip()
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return None
    try:
        return json.loads(data)
    except ValueError:
        return None


_BLOCK_HINTS = {
    "SAFETY": "內容被安全過濾擋下",
    "PROHIBITED_CONTENT": "內容被判定為禁止內容",
    "BLOCKLIST": "內容命中封鎖清單",
    "SPII": "內容含敏感個資",
    "RECITATION": "回覆疑似大量引用受版權保護內容",
    "MALFORMED_FUNCTION_CALL": "模型產生了格式錯誤的工具呼叫",
}


def ensure_not_empty(result: GenerationResult, model: str) -> None:
    if result.text or result.tool_calls:
        return
    reason = result.block_reason or result.finish_reason
    if reason and reason not in ("STOP", "MAX_TOKENS"):
        hint = _BLOCK_HINTS.get(reason, reason)
        raise AgyError(f"模型 {model} 沒有回覆：{hint}。MaiBot 會改用下一個模型。")
    if reason == "MAX_TOKENS":
        raise AgyError(f"模型 {model} 在思考階段就用完輸出上限，沒有產生回覆。請調高 max_tokens 或降低思考強度。")
    raise AgyError(f"模型 {model} 回傳了空內容。")


# --------------------------------------------------------------------------------------
# 回給 MaiBot 的格式
# --------------------------------------------------------------------------------------


def build_host_response(result: GenerationResult, request: dict[str, Any]) -> dict[str, Any]:
    if "item_schema_version" in request:
        items: list[dict[str, Any]] = []
        if result.reasoning:
            items.append(
                {
                    "item_type": "ReasoningItem",
                    "representation": "raw_text",
                    "summary_parts": [],
                    "text_parts": [result.reasoning],
                }
            )
        if result.text:
            items.append({"item_type": "AssistantMessageItem", "parts": [{"type": "text", "text": result.text}]})
        for call in result.tool_calls:
            items.append(
                {
                    "item_type": "FunctionCallItem",
                    "tool_call": {
                        "call_id": call.call_id,
                        "func_name": call.name,
                        "args": call.args,
                        "extra_content": None,
                    },
                }
            )
        return {"output_items": items, "item_schema_version": request["item_schema_version"], "usage": result.usage}
    return {
        "content": result.text,
        "reasoning_content": result.reasoning,
        "tool_calls": [
            {"id": call.call_id, "function": {"name": call.name, "arguments": call.args}} for call in result.tool_calls
        ],
        "usage": result.usage,
    }


def extract_text(response: dict[str, Any]) -> str:
    items = response.get("output_items")
    if isinstance(items, list):
        return "".join(
            _text_of(_parts_to_gemini(item.get("parts")))
            for item in items
            if isinstance(item, dict) and item.get("item_type") == "AssistantMessageItem"
        )
    return str(response.get("content") or "")
