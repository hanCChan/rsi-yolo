"""Opt-in zero-paid client: real CLI, Workspace and Session, no model substitute."""

import hashlib
import json
from pathlib import Path
import sqlite3

from astra_api.contracts import validate_messages
from astra_api.ducc_backend import native_image_prompt
from astra_api.errors import APIError
from astra_api.contracts import parse_model_json
from kernel.common import atomic_json, canonical_json, read_json, sha256_file


class ReadOnlyLedger:
    """Snapshot the real ledger without constructing RequestStore or reserving calls."""

    def __init__(self, path):
        self.path = Path(path)

    def snapshot(self):
        with sqlite3.connect(f"file:{self.path}?mode=ro", uri=True) as db:
            rows = db.execute("SELECT * FROM budget").fetchall()
            if len(rows) != 1:
                raise ValueError("Expected a single ledger budget row")
            row = rows[0]
        return {"max_attempts": row[1], "max_reserved_units": row[2],
                "attempts": row[3], "reserved_units": row[4], "unit": row[5]}


class WireAcceptanceClient:
    """Validate actual model-visible observations then request bounded read-only tools."""

    EXPECTED = {"W037": [19, 4, 12, 6], "W078": [19, 4, 5, 2],
                "W084": [6, 0, 4, 2], "W074": [6, 0, 4, 2]}
    ORDER = ("W037", "W078", "W084", "W074", "W078", "W037", "W074", "W084")
    FIELDS = ("repaired_fn", "broken_tp", "new_fp", "removed_fp")

    def __init__(self, settings, root):
        self.settings, self.root = settings, Path(root)
        self.store = ReadOnlyLedger(settings.state_dir / "ducc_cli/requests.sqlite3")

    def circuit_available(self):
        return True

    @staticmethod
    def _last_calls(messages):
        assistant = next((m for m in reversed(messages)
                          if m["role"] == "assistant" and m.get("tool_calls")), None)
        if not assistant:
            return []
        by_id = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
        return [(call, json.loads(by_id[call["id"]])) for call in assistant["tool_calls"]]

    def _verify(self, messages, step):
        """Check the actual wire, not a handler's internal return value."""
        results = self._last_calls(messages)
        observations = {}
        for call, envelope in results:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "prediction_status" and args["version"] == "W999":
                assert envelope["ok"] is False, "Unknown version silently accepted"
                continue
            if name == "read_case" and args.get("version") == "W084" and "W078" in args["case_id"]:
                assert envelope["ok"] is False, "Cross-version case silently accepted"
                continue
            assert envelope.get("ok"), (name, envelope.get("error"))
            value = envelope["observation"]
            if name == "prediction_status":
                version = args["version"]
                assert value["version"] == version
                assert all(k in value for k in ("business", "object_feedback", "evaluation_set", "change_groups"))
                assert [value["object_feedback"][k] for k in self.FIELDS] == self.EXPECTED[version]
                assert value["evaluation_set"]["images"] == (1024 if version == "W037" else 128)
                observations[version] = value
            elif name == "list_cases":
                version = args["version"]
                assert value["version"] == version and value["total"] == self.EXPECTED[version][0]
                assert all(row["version"] == version and row["case_id"].startswith(f"paired:{version}:")
                           for row in value["cases"])
            elif name == "read_case":
                version = args["version"]
                assert value["version"] == version and value["case_id"] == args["case_id"]
                assert value["before"]["version"] == "W000" and value["after"]["version"] == version
                assert value["before"]["image"] == value["after"]["image"] == value["image"]
                assert value["before"]["gt_index"] == value["after"]["gt_index"] == value["gt_index"]
                assert value["before"]["gt_box"] == value["after"]["gt_box"] == value["gt_box"]
            elif name == "view_case_image":
                assert value["case_id"] == args["case_id"]
                assert len(value["native_images"]) == 2
            elif name == "list_data_programs":
                assert value, "Inherited programs unavailable"
            elif name == "search_knowledge":
                assert value, "Inherited knowledge unavailable"
            elif name == "read_data_artifact":
                assert value.get("program_id") == args["program_id"] and value.get("returned", 0) > 0
                assert any("def " in line or "import " in line for line in value["lines"]), "No source lines returned"
            elif name == "run_research_program":
                assert value["exit_code"] == 0 and not value["timed_out"], value.get("stdout")
                report = parse_model_json(value["stdout"])
                assert report["tensor_shape"] == [20, 256, 1, 1]
                assert report["capture_version"] == "W000"
                assert report["source61_lines"] > 0
                assert not report["candidate_submitted"] and report["inference_calls"] == 0
                assert value["analysis_version"] == args["version"]
        return observations

    def chat(self, messages, *, request_id=None, tools=None):
        """Persist an idempotent scripted response after checking the preceding wire."""
        validate_messages(messages)
        step = int(request_id.rsplit("-d", 1)[1])
        if not 0 <= step < 13:
            raise APIError("acceptance_exhausted", "No acceptance step remains")
        digest = hashlib.sha256(canonical_json({"messages": messages, "tools": tools})).hexdigest()
        trace = self.root / "wire" / f"{step:04d}.json"
        if trace.exists():
            saved = read_json(trace, max_bytes=8 * 1024**2)
            if saved["digest"] != digest:
                raise APIError("acceptance_changed", "Repeated request has a different wire")
            return saved["response"]
        try:
            observations = self._verify(messages, step)
        except (AssertionError, KeyError, ValueError) as error:
            raise APIError("acceptance_failed", f"Wire step {step}: {type(error).__name__}: {str(error)[:600]}") from error
        requests = []
        if step < 8:
            version = self.ORDER[step]
            requests = [("prediction_status", {"version": version}),
                        ("list_cases", {"version": version, "change": "repaired_fn", "limit": 1})]
        elif step == 8:
            # Previous status already contains correctly version-qualified IDs.
            version = "W084"
            reference = observations[version]["change_groups"]["repaired_fn"]["case_refs"][0]["case_id"]
            requests = [("read_case", {"version": version, "case_id": reference}),
                        ("prediction_status", {"version": "W078"})]
        elif step == 9:
            reference = observations["W078"]["change_groups"]["repaired_fn"]["case_refs"][0]["case_id"]
            requests = [("read_case", {"version": "W078", "case_id": reference}),
                        ("view_case_image", {"version": "W078", "case_id": reference}),
                        ("prediction_status", {"version": "W999"}),
                        ("read_case", {"version": "W084", "case_id": reference}),
                        ("list_data_programs", {"limit": 2}),
                        ("search_knowledge", {"query": "W074", "limit": 2})]
        elif step == 10:
            _, images = native_image_prompt(messages)
            assert len(images) == 2, "Native image delivery missing"
            requests = [("prediction_status", {"version": "W074"}),
                        ("list_cases", {"version": "W074", "change": "repaired_fn", "limit": 1})]
        elif step == 11:
            from lab.sandbox import SDK_EXAMPLE
            requests = [("read_data_artifact", {"program_id": 61, "file": "_source.py", "limit": 30})]
            for version in ("W000", "W078"):
                requests.append(("run_research_program", {
                    "version": version, "images": ["20260814600546ra00000075.jpg"],
                    "capture_ids": ["c-88b2811adc430273469304234cd1b943"],
                    "data_program_ids": [61], "code": SDK_EXAMPLE}))
        calls = [{"id": f"accept-{step}-{index}", "type": "function", "function": {
            "name": name, "arguments": canonical_json(args).decode()}}
                 for index, (name, args) in enumerate(requests)]
        response = {"choices": [{"message": {"role": "assistant",
                    "content": None if calls else "Zero-paid wire acceptance completed; not a scientific result.",
                    **({"tool_calls": calls} if calls else {})}}],
                    "usage": {}, "rsi": {"mode": "offline_acceptance", "upstream_verified": False,
                                       "total_cost_usd": 0}}
        trace.parent.mkdir(exist_ok=True)
        atomic_json(trace, {"digest": digest, "messages": messages, "tools": tools,
                            "response": response, "verified_previous_wire": True}, create=True)
        if step == 12:
            atomic_json(self.root / "acceptance-report.json", {
                "passed": True, "api_calls": 0, "inference_calls": 0,
                "versions": self.EXPECTED, "wire_requests": 13,
                "sdk_real_programs": ["W000", "W078"], "source61_read": True,
                "invalid_version_rejected": True, "cross_version_case_rejected": True,
                "native_images": 2, "ledger": self.store.snapshot(),
                "manifest_sha256": sha256_file(self.root / "prompt-manifest.json"),
                "note": "Real CLI/Workspace/Session dispatch; scripted client replaces only paid response."}, create=True)
        return response
