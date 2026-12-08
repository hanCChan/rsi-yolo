"""One explicitly authorized, ledger-bound Sol identity/tool-format check."""
from pathlib import Path
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from astra_api import AstraClient
from astra_api.config import load_settings
from kernel.common import atomic_json, sha256_file


def main():
    config = ROOT / "configs/api_traffic_sol_full.yaml"
    output = ROOT / ".runtime/sol-identity-check"
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    report_path = output / "report.json"
    if report_path.exists():
        raise ValueError("Identity check already completed; no additional paid probe")
    os.environ["RSI_CLI_CAPTURE_DIR"] = str(output / "private-cli-diagnostics")
    client = AstraClient(load_settings(config))
    before = client.store.snapshot()
    response = client.chat([{"role": "user", "content":
        "这是一次最小模型身份和格式验收，不是科研。请仅提出一个宿主工具动作："
        "prediction_status(version='W078')。只通过 structured_output 返回 content 与 tool_calls，"
        "不调用CLI原生工具，不声称已经运行宿主工具。"}],
        tools=[{"type": "function", "function": {
            "name": "prediction_status", "description": "Read previously recorded evaluation; host executes later.",
            "parameters": {"type": "object", "properties": {"version": {"type": "string", "enum": ["W078"]}},
                           "required": ["version"], "additionalProperties": False}}}],
        tool_choice="required", request_id="sol-full-identity-20261207-01")
    metadata = response["rsi"]
    assert response["model"] == "gpt-6.1-sol-满血版"
    assert metadata["reported_models"] == ["gpt-6.1-sol-满血版"]
    assert metadata["requested_effort"] == "max"
    assert len(response["choices"][0]["message"].get("tool_calls", [])) == 1
    report = {"passed": True, "response": response, "budget_before": before,
              "budget_after": client.store.snapshot(), "api_calls": 1,
              "config_sha256": sha256_file(config), "inference_calls": 0,
              "note": "One ledger-bound API check; no host action executed. Effort verified as CLI argument only."}
    atomic_json(report_path, report, create=True)
    print(json.dumps({"passed": True, "model": response["model"], "effort": metadata["requested_effort"],
                      "cost": metadata.get("total_cost_usd"), "context": metadata.get("context_window"),
                      "max_output": metadata.get("max_output_tokens"), "budget": client.store.snapshot()},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
