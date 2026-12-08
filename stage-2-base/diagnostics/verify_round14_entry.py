"""Opt-in real Stage2 entry check; no paid requests, inference or program replay."""
import argparse
import json
from pathlib import Path
import sys
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagnostics.traffic_wire_acceptance import ReadOnlyLedger
from kernel.common import atomic_json, canonical_json, read_json, sha256_file
import run_research_smoke

EXPECTED = {"W085": [13, 3, 6, 0], "W086": [0, 4, 0, 0],
            "W087": [13, 7, 6, 0], "W088": [6, 0, 4, 2]}
FIELDS = ("repaired_fn", "broken_tp", "new_fp", "removed_fp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-id", required=True,
                        help="Fresh acceptance ID; existing artifacts are never overwritten.")
    args = parser.parse_args()
    run_root = ROOT / "traffic-research" / args.session_id
    if run_root.exists():
        raise ValueError("Use a fresh acceptance session ID")
    asset = ROOT / "traffic-research/traffic-w000-01"
    prior = ROOT / "traffic-research/traffic-sol-14"
    ledger = ROOT / ".runtime/api-rsi-v1/ducc_cli/requests.sqlite3"
    protected = [ledger, ROOT.parent / "checkpoint/last.pt",
                 prior / "session.json", prior / "status.json"]
    protected += list((asset / "experience").glob("*.sqlite3"))
    protected += [asset / "registry/versions" / version / "record.json"
                  for version in ("W000", *EXPECTED)]
    before = {str(path): sha256_file(path) for path in protected}
    budget = ReadOnlyLedger(ledger).snapshot()
    wires = []

    class Client:
        def __init__(self, settings):
            self.settings = settings
            self.store = ReadOnlyLedger(ledger)
            assert (settings.model, settings.effort) == ("gpt-6.2-astra", "max")

        def circuit_available(self):
            return True

        def chat(self, messages, *, request_id, tools):
            manifest = read_json(run_root / "prompt-manifest.json", max_bytes=32 * 1024**2)
            assert tools == manifest["tools"]
            assert messages[0] == manifest["system"]
            assert manifest["backend"]["model"] == "gpt-6.2-astra"
            assert manifest["backend"]["requested_effort"] == "max"
            wires.append(request_id)
            if len(wires) == 1:
                calls = []
                for version in EXPECTED:
                    for name, arguments in (
                            ("prediction_status", {"version": version}),
                            ("list_cases", {"version": version, "change": "repaired_fn", "limit": 1})):
                        calls.append((name, arguments))
                calls += [
                    ("list_data_programs", {"limit": 8}),
                    ("read_data_artifact", {"program_id": 94, "file": "_source.py", "limit": 30}),
                    ("read_data_artifact", {"program_id": 94, "file": "binding-and-pathway-report.json",
                                            "limit": 30}),
                    ("search_knowledge", {"query": "P61", "limit": 4}),
                    ("history", {"observation_id": 70}),
                    ("read_case", {"version": "W088", "case_id": "paired:W088:0"}),
                ]
                tool_calls = [{"id": "round14-check-" + str(index), "type": "function",
                               "function": {"name": name, "arguments": canonical_json(value).decode()}}
                              for index, (name, value) in enumerate(calls)]
                message = {"role": "assistant", "content": None, "tool_calls": tool_calls}
            else:
                assistant = next(row for row in reversed(messages) if row.get("tool_calls"))
                results = {row["tool_call_id"]: json.loads(row["content"])
                           for row in messages if row["role"] == "tool"}
                for call in assistant["tool_calls"]:
                    value = json.loads(call["function"]["arguments"])
                    envelope = results[call["id"]]
                    assert envelope["ok"], envelope
                    result = envelope["observation"]
                    name = call["function"]["name"]
                    if name == "prediction_status":
                        assert result["version"] == value["version"]
                        assert result["evaluation_set"]["images"] == 128
                        assert [result["object_feedback"][key] for key in FIELDS] == EXPECTED[value["version"]]
                    elif name == "list_cases":
                        assert result["version"] == value["version"]
                        assert result["total"] == EXPECTED[value["version"]][0]
                        assert all(row["version"] == value["version"]
                                   and row["case_id"].startswith("paired:" + value["version"] + ":")
                                   for row in result["cases"])
                    elif name == "list_data_programs":
                        assert any(row["id"] == 94 and row["source_available"]
                                   for row in result["programs"])
                    elif name == "read_data_artifact":
                        assert result["returned"] > 0 and result["program_id"] == 94
                    elif name == "search_knowledge":
                        assert result["entries"] and any("P61" in row["statement"]
                                                       for row in result["entries"]), "Inherited knowledge not retrievable"
                    elif name == "history":
                        assert result["id"] == 70 and result["observation"]
                    elif name == "read_case":
                        assert result["version"] == "W088" and result["case_id"] == "paired:W088:0"
                        assert result["before"]["version"] == "W000" and result["after"]["version"] == "W088"
                        assert result["before"]["gt_box"] == result["after"]["gt_box"]
                message = {"role": "assistant", "content": "Zero-paid entry accepted; not research."}
            return {"choices": [{"message": message}], "usage": {},
                    "rsi": {"mode": "offline_acceptance", "upstream_verified": False, "total_cost_usd": 0}}

    argv = [
        "run_research_smoke.py", "--session-id", args.session_id,
        "--asset-session", "traffic-w000-01", "--inherit-from", "traffic-sol-14",
        "--stage1-setup", str(ROOT.parent / "stage-1/business-traffic-w000-gpubound/setup.json"),
        "--research-set-setup", str(ROOT / "splits/traffic-research-1024-v1/manifest.json"),
        "--api-config", str(ROOT / "configs/api_traffic_learning_09.yaml"),
        "--goal-file", str(ROOT / "prompts/traffic_astra_round15.md"),
        "--decisions", "2", "--steps", "2", "--max-seconds", "7200",
        "--focused-round", "--open-layer-exploration", "--device", "cuda:3",
    ]
    with mock.patch.object(sys, "argv", argv), \
            mock.patch("lab.traffic_research.AstraClient", side_effect=AssertionError("Paid API forbidden")), \
            mock.patch("adapters.yolo26.Yolo26Adapter.evaluate", side_effect=AssertionError("Evaluation forbidden")), \
            mock.patch("adapters.yolo26.Yolo26Adapter.forward", side_effect=AssertionError("Forward forbidden")):
        run_research_smoke.main(client_factory=Client)
    after = ReadOnlyLedger(ledger).snapshot()
    assert after == budget, "Paid ledger changed"
    assert all(sha256_file(path) == digest for path, digest in before.items()), "Protected assets changed"
    status = read_json(run_root / "status.json", max_bytes=32 * 1024**2)
    assert status["decisions"] == 2 and not status["pending"] and not status["evaluations"]
    assert status["actual_gpu_forward_calls"] == 0 and status["api_cost_usd"] == 0
    report = {"passed": True, "model": "gpt-6.2-astra", "requested_effort": "max",
              "live_api_availability_tested": False, "api_calls": 0, "inference_calls": 0,
              "programs_reexecuted": 0, "round14_changes": EXPECTED,
              "p94_source_and_report_retrieved": True, "inherited_knowledge_retrieved": True,
              "round14_observation70_retrieved": True,
              "protected_files_unchanged": before, "ledger_before": budget, "ledger_after": after,
              "wire_requests": wires, "note": "Real initialization/Session/tool wire with scripted client; not RSI."}
    atomic_json(run_root / "round14-entry-acceptance.json", report, create=True)
    print(json.dumps({"passed": True, "report": str(run_root / "round14-entry-acceptance.json"),
                      "paid_calls": 0, "program_replays": 0}))


if __name__ == "__main__":
    main()
