"""Validate the local contract; upstream-specific options live in its adapter."""

import json
from .errors import APIError


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def parse_json(raw):
    try:
        value = json.loads(
            raw, object_pairs_hook=_unique_object,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")),
        )
        canonical(value)  # Also rejects overflow such as 1e309.
        return value
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise APIError("invalid_json", "请求必须是合法、无重复键的 JSON。") from None


def parse_model_json(raw):
    """Read one unambiguous JSON value from a model response, never execute text.

    A lexical delimiter scan respects escapes/quotes inside Python code strings.
    Complete JSON is preferred. Fences/prose are accepted only when there is one
    standalone JSON object/array; multiple objects or malformed JSON-shaped spans
    are rejected. Tool names, arguments and permissions are validated afterwards.
    """
    if not isinstance(raw, str):
        raise APIError("invalid_json", "模型响应必须是JSON文本。")
    text = raw.strip()
    try:
        return parse_json(text)
    except APIError:
        pass
    candidates, invalid = [], False
    index = 0
    while index < len(text):
        if text[index] not in "{[":
            index += 1
            continue
        start, stack, quoted, escaped = index, [], False, False
        end = None
        for pos in range(start, len(text)):
            char = text[pos]
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
                continue
            if char == '"':
                quoted = True
            elif char in "{[":
                stack.append(char)
            elif char in "}]":
                if not stack or (stack.pop(), char) not in (("{", "}"), ("[", "]")):
                    break
                if not stack:
                    end = pos + 1
                    break
        if end is None:
            # Never select a nested object from a truncated enclosing payload.
            invalid = True
            break
        chunk = text[start:end]
        try:
            candidates.append(parse_json(chunk))
        except APIError:
            # Harmless prose braces need not be JSON; JSON-shaped invalid data
            # (duplicates/nonfinite/malformed fields) cannot be bypassed.
            if chunk[1:].lstrip().startswith(('"', "{", "[", "]")):
                invalid = True
        index = end
    if invalid or not candidates:
        raise APIError("invalid_json", "模型响应没有唯一合法JSON；请只返回完整JSON，不加解释或重复键。")
    if len(candidates) != 1:
        raise APIError("ambiguous_json", "模型响应含多个JSON候选，未执行任何动作；请只返回一个JSON对象。")
    return candidates[0]


def canonical(value):
    try:
        return json.dumps(
            value, ensure_ascii=False, allow_nan=False,
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        raise APIError("invalid_json", "请求不能包含非 JSON 值。") from None


def positive_integer(value, field, maximum):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise APIError("invalid_request", f"{field} 必须是 1 到 {maximum} 之间的整数。")
    return value


def validate_messages(messages, *, max_messages=256, max_bytes=262144):
    if not isinstance(messages, list) or not 1 <= len(messages) <= max_messages:
        raise APIError("invalid_request", f"messages 必须含 1 到 {max_messages} 条消息。")
    result = []
    for item in messages:
        if not isinstance(item, dict):
            raise APIError("invalid_request", "每条 message 必须是对象。")
        if set(item) - {"role", "content", "name", "tool_calls", "tool_call_id"}:
            raise APIError("invalid_request", "message 包含未支持的字段。")
        role = item.get("role")
        if not isinstance(role, str) or role not in {"system", "developer", "user", "assistant", "tool"}:
            raise APIError("invalid_request", "message role 不受支持。")
        if role in {"system", "developer"} and not isinstance(item.get("content"), str):
            raise APIError("invalid_request", "system/developer content 必须是文本。")
        content = item.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise APIError("invalid_request", "content 必须是文本、内容块列表或 null。")
        if isinstance(content, list):
            for block in content:
                # The first adapter is text-only: no URL fetching or image upload.
                if (not isinstance(block, dict) or set(block) != {"type", "text"}
                        or block.get("type") != "text" or not isinstance(block.get("text"), str)):
                    raise APIError("invalid_request", "当前接口仅接受 text 内容块。")
        if role == "tool":
            if not isinstance(item.get("tool_call_id"), str) or not item["tool_call_id"]:
                raise APIError("invalid_request", "tool 消息必须带 tool_call_id。")
        if "name" in item and (not isinstance(item["name"], str) or len(item["name"]) > 128):
            raise APIError("invalid_request", "message name 无效。")
        calls = item.get("tool_calls")
        if calls is not None:
            if role != "assistant" or not isinstance(calls, list) or not 1 <= len(calls) <= 32:
                raise APIError("invalid_request", "tool_calls 必须是 assistant 的非空列表。")
            for call in calls:
                if not isinstance(call, dict) or set(call) != {"id", "type", "function"}:
                    raise APIError("invalid_request", "tool_call 格式无效。")
                fun = call["function"]
                if (not isinstance(call["id"], str) or not call["id"]
                        or call["type"] != "function" or not isinstance(fun, dict)
                        or set(fun) != {"name", "arguments"} or not isinstance(fun["name"], str)
                        or not fun["name"] or not isinstance(fun["arguments"], str)):
                    raise APIError("invalid_request", "function tool_call 格式无效。")
        if content is None and not calls:
            raise APIError("invalid_request", "message 必须含 content 或 tool_calls。")
        result.append(dict(item))
    if len(canonical(result)) > max_bytes:
        raise APIError("request_too_large", "messages 超过接口字节上限。")
    return result


def validate_tools(tools):
    if tools is None:
        return None
    if not isinstance(tools, list) or not 1 <= len(tools) <= 32:
        raise APIError("invalid_request", "tools 必须含 1 到 32 个函数定义。")
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or set(tool) != {"type", "function"} or tool["type"] != "function":
            raise APIError("invalid_request", "只支持 function tools。")
        fun = tool["function"]
        if not isinstance(fun, dict) or set(fun) - {"name", "description", "parameters", "strict"}:
            raise APIError("invalid_request", "function 定义格式无效。")
        name = fun.get("name")
        if not isinstance(name, str) or not name or len(name) > 128 or name in names:
            raise APIError("invalid_request", "工具名称无效或重复。")
        names.add(name)
        if "description" in fun and not isinstance(fun["description"], str):
            raise APIError("invalid_request", "工具 description 必须是文本。")
        if "parameters" in fun and not isinstance(fun["parameters"], dict):
            raise APIError("invalid_request", "工具 parameters 必须是 JSON Schema 对象。")
        if "strict" in fun and not isinstance(fun["strict"], bool):
            raise APIError("invalid_request", "工具 strict 必须是布尔值。")
    if len(canonical(tools)) > 65536:
        raise APIError("request_too_large", "工具定义超过接口字节上限。")
    return tools
