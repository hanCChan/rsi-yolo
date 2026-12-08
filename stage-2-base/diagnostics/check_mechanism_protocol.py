"""Validate prepared tools and real existing captures, without Astra or inference."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernel.common import atomic_json, read_json, sha256_file
from lab.workspace import ResearchWorkspace
from lab.captures import CaptureStore
from experience.prediction_records import PredictionStore
from astra_api.ducc_backend import native_image_prompt

run = ROOT / "traffic-research/traffic-mechanism-10-ready"
output = ROOT / ".runtime/mechanism-protocol-ready-check"
output.mkdir(parents=True, exist_ok=True)
if (output / "report.json").exists():
    raise ValueError("Existing successful report is preserved")
session = read_json(run / "session.json")
manifest = read_json(run / "prompt-manifest.json")
system = session["messages"][0]["content"]
assert hashlib.sha256(system.encode()).hexdigest() == manifest["system_sha256"]
assert session["metadata"]["research_prompt_sha256"] == manifest["system_sha256"]
assert "本轮必须实际探索 Backbone 和 Neck" not in system
image = ROOT.parent / "datasets/images/val_coco_part_4/20260814601156ra00000017.jpg"
workspace = ResearchWorkspace.__new__(ResearchWorkspace)
workspace.root = run / "workspace"
workspace.prediction_store = PredictionStore(
    ROOT / "traffic-research/traffic-w000-01/experience/predictions.sqlite3")
from kernel.common import Journal
workspace.journal = Journal(workspace.root / "journal.jsonl")
workspace.evidence_version = "W000"
workspace.baseline = "W000"
workspace._cases_cache = {}
workspace.data_view = {}
workspace.images = [image]
workspace.capture_store = CaptureStore(ROOT / ".runtime/capture-failure-after/captures",
                                      approved_images=[image])
workspace._record = lambda *args, **kwargs: None
counts = {}
for version, expected in (("W078", [19, 4, 5, 2]), ("W084", [6, 0, 4, 2]),
                          ("W074", [6, 0, 4, 2])):
    status = workspace.prediction_status({"version": version})
    feedback = status["object_feedback"]
    actual = [feedback[k] for k in ("repaired_fn", "broken_tp", "new_fp", "removed_fp")]
    assert actual == expected
    page = workspace.list_cases({"version": version, "change": "repaired_fn", "limit": 2})
    record = workspace.read_case({"version": version, "case_id": page["cases"][0]["case_id"]})
    assert record["change"] == "repaired_fn"
    counts[version] = actual
ids = [r["capture_id"] for r in workspace.capture_store.list(limit=2)]
case_id = "20260814601156ra00000017.jpg:low_confidence_fn:g1:pNone"
view = workspace.view_case_image({"case_id": case_id, "capture_ids": ids,
                                 "feature_modules": ["model.19"]})
messages = [{"role": "assistant", "tool_calls": [{
    "id": "check", "function": {"name": "view_case_image", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "check", "content":
     json.dumps({"ok": True, "observation": view})}]
_, attachments = native_image_prompt(messages)
assert len(attachments) == 2
report = {"api_calls": 0, "inference_calls": 0, "actual_prompt_hash_verified": True,
          "prompt_manifest": manifest, "feedback": counts,
          "native_attachment_count": len(attachments), "feature_view": view["feature_view"],
          "note": "Prepared prompt/tool delivery and rendering verified; no new Astra research or causal finding."}
atomic_json(output / "report.json", report, create=True)
print(json.dumps({key: value for key, value in report.items() if key != "feature_view"}, ensure_ascii=False))
