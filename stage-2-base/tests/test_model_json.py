"""Zero-paid tests, including the actual saved failed DeepSeek response."""
import json
from pathlib import Path
import pytest
from astra_api.contracts import parse_model_json, parse_json
from astra_api.errors import APIError


def test_prose_fences_and_python_strings():
    value = {"content": "inspect", "tool_calls": [{"name": "run_research_program",
             "arguments": {"code": 'print({"x": "\\\"quote\\\""});\n# } ] {'}}]}
    raw = json.dumps(value)
    for text in (raw, "Brief explanation.\n" + raw, "```json\n" + raw + "\n```",
                 "Explanation\n```json\n" + raw + "\n```\nDone."):
        assert parse_model_json(text) == value


@pytest.mark.parametrize("text", [
    '{"content":"a","content":"b","tool_calls":[]}',
    '{"content":NaN,"tool_calls":[]}', '{"content":1e309,"tool_calls":[]}',
    '{"content":"a","tool_calls":[]} {"content":"b","tool_calls":[]}',
    'Explain {"content":"a","tool_calls":[]', 'Explain {"a":1,"a":2}',
])
def test_unsafe_or_ambiguous_json_rejected(text):
    with pytest.raises(APIError):
        parse_model_json(text)


def test_actual_round13_response_parses_without_running_its_code():
    path = Path(__file__).resolve().parents[1] / (
        "traffic-research/traffic-mechanism-13/private-cli-diagnostics/"
        "cli-116975-140384183124544-1796637376824114513.stdout.json")
    if not path.exists():
        pytest.skip("Saved live artifact not present in this checkout")
    envelope = parse_json(path.read_text())
    action = parse_model_json(envelope["result"])
    assert set(action) == {"content", "tool_calls"}
    assert len(action["tool_calls"]) == 1
    assert action["tool_calls"][0]["name"] == "run_research_program"
    args = action["tool_calls"][0]["arguments"]
    assert args["version"] == "W079"
    compile(args["code"], "<unexecuted-historical-code>", "exec")
    from astra_api.schema import validate
    manifest = parse_json((path.parents[1] / "prompt-manifest.json").read_text())
    schema = next(tool["function"]["parameters"] for tool in manifest["tools"]
                  if tool["function"]["name"] == "run_research_program")
    validate(args, schema)


def test_actual_round13_response_uses_unchanged_backend_fallback(tmp_path):
    """Full host API validation of the saved response; executor never runs CLI/code."""
    from dataclasses import replace
    from astra_api import AstraClient
    from astra_api.config import load_settings
    from astra_api.ducc_backend import DuccBackend
    from astra_api.store import RequestStore
    root = Path(__file__).resolve().parents[1]
    run = root / "traffic-research/traffic-mechanism-13"
    path = run / "private-cli-diagnostics/cli-116975-140384183124544-1796637376824114513.stdout.json"
    if not path.exists():
        pytest.skip("Saved round13 response unavailable")
    raw = path.read_bytes()
    envelope = parse_json(raw)
    model = next(iter(envelope["modelUsage"]))
    manifest = parse_json((run / "prompt-manifest.json").read_bytes())
    settings = replace(load_settings(environ={"RSI_DUCC_USERNAME": "test-account"}),
                       state_dir=tmp_path, model=model)
    calls = []

    def executor(*args, **kwargs):
        calls.append(1)
        return raw

    client = AstraClient(settings, backend=DuccBackend(settings, executor=executor),
                         store=RequestStore(tmp_path / "requests.sqlite3",
                                            max_attempts=2, max_reserved_units=2000000))
    messages = [{"role": "user", "content": "recorded fixture only"}]
    response = client.chat(messages, tools=manifest["tools"], request_id="round13-fixture")
    action = parse_model_json(envelope["result"])
    assert json.loads(response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == (
        action["tool_calls"][0]["arguments"])
    assert client.recover_response(messages, tools=manifest["tools"], request_id="round13-fixture") == response
    assert calls == [1]


def test_only_completed_model_formatting_failures_are_recoverable():
    from lab.traffic_research import recoverable_model_error
    assert recoverable_model_error(APIError("invalid_json", "synthetic"))
    assert recoverable_model_error(APIError("ambiguous_json", "synthetic"))
    assert not recoverable_model_error(APIError("version_not_found", "synthetic"))
    assert not recoverable_model_error(APIError("provenance_mismatch", "synthetic"))
    assert not recoverable_model_error(APIError("cli_budget_exceeded", "synthetic"))
    assert not recoverable_model_error(APIError("cli_failed", "synthetic", details={"category": "unknown"}))
