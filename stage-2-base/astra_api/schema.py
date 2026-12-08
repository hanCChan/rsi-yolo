"""A deliberately bounded JSON Schema subset for host action arguments.

This is not a complete jsonschema implementation. Unsupported keywords are
rejected rather than silently ignored. The CLI also receives the output schema.
"""

import math
from .contracts import canonical
from .errors import APIError

KEYWORDS = {
    "type", "properties", "required", "additionalProperties", "items", "enum", "const",
    "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum",
    "description", "title",
}
TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return isinstance(value, int)


def check_schema(schema, *, depth=0):
    if depth > 16 or not isinstance(schema, dict) or set(schema) - KEYWORDS:
        raise APIError("unsupported_schema", "仅支持 README 说明的有界 JSON Schema 子集。")
    types = schema.get("type")
    if types is not None:
        types = [types] if isinstance(types, str) else types
        if not isinstance(types, list) or not types or any(not isinstance(t, str) or t not in TYPES for t in types):
            raise APIError("unsupported_schema", "JSON Schema type 无效。")
    properties = schema.get("properties", {})
    if not isinstance(properties, dict) or any(not isinstance(k, str) for k in properties):
        raise APIError("unsupported_schema", "JSON Schema properties 无效。")
    required = schema.get("required", [])
    if not isinstance(required, list) or any(not isinstance(k, str) or k not in properties for k in required):
        raise APIError("unsupported_schema", "JSON Schema required 必须指向 properties。")
    for child in properties.values():
        check_schema(child, depth=depth + 1)
    if "items" in schema:
        check_schema(schema["items"], depth=depth + 1)
    additional = schema.get("additionalProperties", True)
    if not isinstance(additional, bool):
        raise APIError("unsupported_schema", "additionalProperties 目前只接受布尔值。")
    for keyword in ("minItems", "maxItems", "minLength", "maxLength"):
        if keyword in schema and (isinstance(schema[keyword], bool)
                                  or not isinstance(schema[keyword], int) or schema[keyword] < 0):
            raise APIError("unsupported_schema", "JSON Schema 长度约束无效。")
    for keyword in ("minimum", "maximum"):
        if keyword in schema and not finite_number(schema[keyword]):
            raise APIError("unsupported_schema", "JSON Schema 数值约束无效。")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise APIError("unsupported_schema", "JSON Schema enum 必须是非空列表。")
    if len(canonical(schema)) > 65536:
        raise APIError("unsupported_schema", "JSON Schema 超过大小上限。")


def validate(value, schema, *, depth=0, path="$"):
    """Validate and report the exact JSON path, so a model can repair its output."""
    if depth > 32:
        raise APIError("schema_mismatch", f"{path}: 嵌套超过上限")
    checks = {
        "object": isinstance(value, dict), "array": isinstance(value, list),
        "string": isinstance(value, str), "boolean": isinstance(value, bool), "null": value is None,
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": finite_number(value),
    }
    types = schema.get("type")
    if types is not None:
        types = [types] if isinstance(types, str) else types
        if not any(checks[t] for t in types):
            raise APIError("schema_mismatch", f"{path}: 需要类型 {'|'.join(types)}")
    if "enum" in schema and canonical(value) not in {canonical(item) for item in schema["enum"]}:
        raise APIError("schema_mismatch", f"{path}: 值不在 enum 中")
    if "const" in schema and canonical(value) != canonical(schema["const"]):
        raise APIError("schema_mismatch", f"{path}: 值不等于 const")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        missing = set(schema.get("required", [])) - set(value)
        if missing:
            raise APIError("schema_mismatch", f"{path}: 缺少必需字段 {sorted(missing)}")
        extra = set(value) - set(props)
        if schema.get("additionalProperties") is False and extra:
            raise APIError("schema_mismatch", f"{path}: 含未声明字段 {sorted(extra)}")
        for name, child in value.items():
            if name in props:
                validate(child, props[name], depth=depth + 1, path=f"{path}.{name}")
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 1000000):
            raise APIError("schema_mismatch", f"{path}: 数组长度不满足声明")
        if "items" in schema:
            for index, child in enumerate(value):
                validate(child, schema["items"], depth=depth + 1, path=f"{path}[{index}]")
    if isinstance(value, str):
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 10000000):
            raise APIError("schema_mismatch", f"{path}: 文本长度不满足声明")
    if checks["number"]:
        if not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf):
            raise APIError("schema_mismatch", f"{path}: 数值超出上下界")
