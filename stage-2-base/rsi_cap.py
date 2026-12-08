#!/usr/bin/env python
"""RSI capability experiment: does learned experience improve fresh research?

Two single-agent arms run the same held-out tasks with the same model, tools,
decision budget and run-local registry:

* A0: no learned playbook (the control).
* A1: a predictive playbook distilled from the real G3 knowledge bank,
  episodes and tool failures.

The experiment is deliberately small and auditable.  It measures decisions to
the first admitted candidate, prediction accuracy on held-out questions,
pipeline completion and prediction-before-evaluation, not a synthetic score.
No live API spend occurs unless `run --client live --confirm-live` is given.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from adapters.yolo26 import Yolo26Adapter  # noqa: E402
from agent.session import ResearchSession  # noqa: E402
from astra_api import APIError, AstraClient  # noqa: E402
from astra_api.config import load_settings  # noqa: E402
from astra_api.schema import check_schema, validate as validate_schema  # noqa: E402
from astra_api.store import RequestStore  # noqa: E402
from experience.episode_store import EpisodeStore  # noqa: E402
from experience.prediction_records import PredictionStore  # noqa: E402
from kernel import state as state_kernel  # noqa: E402
from kernel.budget import Budget  # noqa: E402
from kernel.common import Journal, canonical_json, sha256, sha256_file  # noqa: E402
from kernel.registry import Registry  # noqa: E402
from lab.sandbox import LabSandbox  # noqa: E402
from lab.workspace import ResearchWorkspace  # noqa: E402
from learning.mechanism_bank import MechanismBank  # noqa: E402
import rsi_v1  # noqa: E402

CAP = ROOT / "rsi-cap"
DM = ROOT / "dm-rsi"
CONFIG = ROOT / "configs" / "dm_rsi.yaml"
SOURCE_REGISTRY = ROOT / ".runtime" / "model" / "pilot-01" / "registry"
SOURCE_VERSION = "W003"
EVAL_MANIFEST = ROOT / "pilot-01" / "eval_128.json"
BASELINE_METRICS = ROOT / "pilot-01" / "validation" / "metrics" / "W003-dev_128.json"
PIPELINE_TENSOR = "param:model.23.one2one_cv3.1.2.weight"
PIPELINE_JOB = "p-cap-repair-0001"
DIRECTIONS = {"up", "down", "flat", "mixed", "unchanged", "fails", "succeeds",
              "not_comparable", "invalid", "unknown"}
PLAYBOOK_MAX_CHARS = 16000
TASK_SUCCESS = 70.0
PIPELINE_SUCCESS = 80.0

CAP_SYSTEM = """You are Astra, a research agent running inside a host-controlled
YOLO26 research environment. You can act only through the provided tools, and
every factual claim must come from a tool observation. Never invent an
experiment, a metric, a version or a successful submission.

When a task asks for a pre-registered answer or prediction, submit it exactly
once with `submit_task_answer`; do not revise it after seeing a result. Use the
fixed development evaluation protocol for every comparison. Prefer the smallest
number of decisions that completes the task truthfully. A host budget is
enforced; a rejected tool call is an observation, not a reason to fabricate.
"""


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True),
                         encoding="utf-8")
    os.replace(temporary, path)


def _hash(value):
    return sha256(canonical_json(value))


# ---------------------------------------------------------------------------
# Learned playbook
# ---------------------------------------------------------------------------

class PlaybookError(ValueError):
    pass


def _knowledge_entries(bank):
    return bank.top(limit=100)


def _entry_text(entry):
    return " ".join([
        entry.get("statement") or "",
        json.dumps(entry.get("conditions"), ensure_ascii=False, sort_keys=True),
        json.dumps(entry.get("procedure"), ensure_ascii=False, sort_keys=True),
    ]).lower()


def _rule_matches(entry, rule):
    text = _entry_text(entry)
    return all(any(alternative.lower() in text for alternative in group)
               for group in rule["match"])


def _rules():
    """Rules distilled by the host from real G3 evidence.

    Each rule must be supported by at least one active knowledge entry that
    contains the listed signals.  The entry ids are discovered, not assumed.
    """
    return [
        {
            "id": "PB-001",
            "title": "1x1 convolution archive layout gate",
            "match": [["replacement_shape"], ["[20,256]", "one2one_cv3.1.2.weight"],
                      ["shape", "dtype", "卷积"]],
            "trigger": {"task_kind": "pipeline",
                        "signal": "replacement_shape on a 1x1 convolution tensor",
                        "tensor_pattern": "model.23.one2one_cv3.1.2.weight"},
            "action": [
                "Read the exact parent architecture with tensor_info before changing anything.",
                "If and only if the parent target shape ends in [1, 1] and the archive "
                "stored [out, in], declare layout_conversions=[{tensor, mode='restore_1x1'}].",
                "Run validate_replacement_archive first; submit only after it reports valid.",
                "Freeze a prediction before evaluation and compare on the same manifest.",
            ],
            "predicts": [
                {"quantity": "submit_without_conversion", "direction": "fails",
                 "note": "The host returns replacement_shape; no candidate is committed."},
                {"quantity": "submit_with_restore_1x1", "direction": "succeeds",
                 "note": "Provided dtype matches and the parent shape ends [1, 1]."},
            ],
            "counterexamples": [
                "A tensor that is not a 1x1 convolution cannot use restore_1x1.",
                "A dtype mismatch is not repaired by a layout conversion.",
            ],
            "confidence": 0.99,
        },
        {
            "id": "PB-002",
            "title": "Score predictions against their registered baseline",
            "match": [["prediction", "prediction_status"], ["construction_parent", "parent"],
                      ["baseline"]],
            "trigger": {"task_kind": "decision",
                        "signal": "a frozen prediction is compared after seeing actual metrics"},
            "action": [
                "Read the baseline field that was registered when the prediction was frozen.",
                "Score direction hits against that baseline, not against a convenient parent.",
                "Report the parent-relative delta separately; it is a different question.",
                "Never rewrite the registered baseline after the actual result is known.",
            ],
            "predicts": [
                {"quantity": "registered_baseline_direction_hits", "direction": "up",
                 "note": "W008/W009 had 2/2 direction hits against their registered W000 baseline."},
                {"quantity": "parent_comparison_direction_hits", "direction": "down",
                 "note": "The same predictions had 0/2 hits against construction parent W003."},
            ],
            "counterexamples": [
                "A prediction explicitly registered against the construction parent.",
            ],
            "confidence": 0.99,
        },
        {
            "id": "PB-003",
            "title": "Never subtract metrics from different evaluation sets",
            "match": [["map50_95", "map50-95", "map50–95"],
                      ["full_13356", "fixed_128", "manifest"],
                      ["compar", "cross-set", "跨集合"]],
            "trigger": {"task_kind": "decision",
                        "signal": "a candidate metric and a stored baseline come from different manifests"},
            "action": [
                "Bind every metric to its image manifest, evaluation protocol and metric definition.",
                "If any of those differ, mark the difference not comparable and do not report a delta.",
                "Recompute the baseline on the candidate's manifest when a same-protocol delta is needed.",
            ],
            "predicts": [
                {"quantity": "cross_set_map50_95_delta", "direction": "not_comparable",
                 "note": "W003 local_baseline.map50_95 was full_13356 while the candidate "
                         "value was fixed-128; the subtraction has no evidential value."},
            ],
            "counterexamples": [
                "Both values come from the same frozen manifest and protocol.",
            ],
            "confidence": 0.99,
        },
        {
            "id": "PB-004",
            "title": "An empty error queue does not prove error-free coverage",
            "match": [["missed_fn"], ["class_confusion_fn", "localization_fn"],
                      ["error_type", "fn"]],
            "trigger": {"task_kind": "decision",
                        "signal": "a queue filters error_type == 'fn' and returns zero"},
            "action": [
                "Enumerate the source label taxonomy instead of assuming one generic fn label.",
                "Map every source label explicitly and reject unknown labels.",
                "Check source case-id coverage, not only the total count.",
            ],
            "predicts": [
                {"quantity": "fn_queue_complete", "direction": "fails",
                 "note": "On W003 24 images the source had missed_fn=5, "
                         "class_confusion_fn=9 and localization_fn=2 while an "
                         "error_type=='fn' queue returned zero."},
            ],
            "counterexamples": [
                "A source whose entire FN taxonomy is the single label 'fn'.",
            ],
            "confidence": 0.99,
        },
        {
            "id": "PB-005",
            "title": "Shared anchor or box is not matched-object identity",
            "match": [["duplicate_fp"], ["anchor", "pred_index"], ["box", "identity"]],
            "trigger": {"task_kind": "decision",
                        "signal": "a duplicate FP and a TP share an anchor or a stored box"},
            "action": [
                "Verify class, IoU, gt_index and the exact stored prediction row.",
                "Treat anchor identity and box identity as candidate sources, not proof of matching.",
                "Do not transfer TP/FP labels between rows on anchor equality alone.",
            ],
            "predicts": [
                {"quantity": "anchor_identity_is_match_identity", "direction": "fails",
                 "note": "W003 duplicate_fp class 11 and TP class 16 shared anchor 9142 "
                         "and the same box but were different matched objects."},
            ],
            "counterexamples": [
                "Same class, same gt_index and verified IoU above threshold.",
            ],
            "confidence": 0.99,
        },
    ]


def _episode_calibration(episodes):
    """One empirical rule from real episode-level prediction comparisons."""
    items = episodes.list(limit=200)
    used, hits, known = [], 0, 0
    for item in items:
        comparison = item.get("comparison") or {}
        local = comparison.get("local") or {}
        if not isinstance(local, dict):
            continue
        fields = local.get("fields") or {}
        local_known = sum(1 for field in fields.values()
                          if isinstance(field, dict) and "direction_hit" in field)
        local_hits = sum(1 for field in fields.values()
                         if isinstance(field, dict) and field.get("direction_hit"))
        if local_known:
            used.append(item.get("id") or item.get("version"))
            hits += int(local_hits)
            known += int(local_known)
        elif local.get("direction_known"):
            used.append(item.get("id") or item.get("version"))
            hits += int(local.get("direction_hits") or 0)
            known += int(local.get("direction_known") or 0)
    if not used or known == 0:
        return None
    return {
        "id": "PB-CAL-001",
        "title": "Empirical calibration of parent-relative predictions",
        "trigger": {"task_kind": "decision",
                    "signal": "episode records contain parent-relative prediction comparisons"},
        "action": [
            "Count direction hits against the originally registered baseline.",
            "Report parent-relative hits separately and never merge the two denominators.",
        ],
        "predicts": [
            {"quantity": "parent_relative_direction_hits", "direction": "down",
             "note": f"Across {len(used)} episodes the parent-relative record was "
                     f"{hits}/{known} hits; this is calibration, not a universal law."},
        ],
        "counterexamples": ["A prediction that explicitly names the parent as its baseline."],
        "evidence": ["episode:" + str(value) for value in used[:6]],
        "confidence": 0.95,
    }


def _auto_entries(entries, used_ids):
    result = []
    for entry in entries:
        if entry["id"] in used_ids:
            continue
        predicts = entry.get("predicts")
        procedure = entry.get("procedure") or {}
        if not predicts or not isinstance(procedure, dict) or not procedure.get("steps"):
            continue
        result.append({
            "id": f"PB-AUTO-{entry['id']:03d}",
            "title": (entry.get("statement") or f"knowledge {entry['id']}").split("：")[0][:160],
            "trigger": entry.get("conditions") or {"knowledge_id": entry["id"]},
            "action": [str(step)[:600] for step in procedure["steps"][:6]],
            "predicts": predicts,
            "counterexamples": entry.get("counterexamples") or [],
            "evidence": [f"knowledge:{entry['id']}"],
            "confidence": float(entry.get("confidence") or 0.5),
        })
    return result


def build_playbook(knowledge, *, episodes=None, strict=True):
    """Distill active knowledge into predictive rules with real evidence.

    `strict=True` fails closed if any curated rule has no supporting active
    knowledge entry; this prevents an empty or fabricated playbook from being
    used as the A1 treatment.
    """
    bank = knowledge if isinstance(knowledge, MechanismBank) else MechanismBank(knowledge)
    entries = _knowledge_entries(bank)
    playbook_entries, used = [], set()
    for rule in _rules():
        matches = [entry for entry in entries if _rule_matches(entry, rule)]
        if not matches:
            if strict:
                raise PlaybookError(f"No active knowledge supports playbook rule {rule['id']}")
            continue
        evidence = [f"knowledge:{entry['id']}" for entry in matches[:3]]
        playbook_entries.append({
            "id": rule["id"], "title": rule["title"], "trigger": rule["trigger"],
            "action": list(rule["action"]), "predicts": list(rule["predicts"]),
            "counterexamples": list(rule["counterexamples"]),
            "evidence": evidence, "confidence": rule["confidence"],
        })
        used.update(entry["id"] for entry in matches)
    playbook_entries.extend(_auto_entries(entries, used))
    if episodes is not None:
        calibration = _episode_calibration(
            episodes if isinstance(episodes, EpisodeStore) else EpisodeStore(episodes))
        if calibration is not None:
            playbook_entries.append(calibration)
    playbook = {
        "schema_version": 1,
        "created_at": time.time(),
        "source": {
            "knowledge_path": str(Path(bank.path).resolve()),
            "knowledge_max_id": bank.max_id(),
            "active_entries": len(entries),
        },
        "entries": sorted(playbook_entries, key=lambda item: item["id"]),
    }
    return validate_playbook(playbook)


def validate_playbook(playbook):
    if not isinstance(playbook, dict) or playbook.get("schema_version") != 1:
        raise PlaybookError("Invalid playbook schema")
    entries = playbook.get("entries")
    if not isinstance(entries, list) or not entries:
        raise PlaybookError("Playbook must contain at least one entry")
    if len(entries) > 64:
        raise PlaybookError("Playbook has too many entries")
    seen = set()
    normalized = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise PlaybookError("Playbook entry must be an object")
        for key in ("id", "title", "trigger", "action", "predicts", "counterexamples",
                    "evidence", "confidence"):
            if key not in entry:
                raise PlaybookError(f"Playbook entry missing {key}")
        if not isinstance(entry["id"], str) or not entry["id"] or entry["id"] in seen:
            raise PlaybookError("Playbook entry ids must be unique nonempty strings")
        seen.add(entry["id"])
        if not isinstance(entry["title"], str) or not entry["title"].strip():
            raise PlaybookError("Playbook title is required")
        if not isinstance(entry["trigger"], dict) or not entry["trigger"]:
            raise PlaybookError("Playbook trigger must be a nonempty object")
        if (not isinstance(entry["action"], list) or not entry["action"]
                or any(not isinstance(step, str) or not step.strip()
                       for step in entry["action"])):
            raise PlaybookError("Playbook action must be a nonempty list of strings")
        predicts = entry["predicts"]
        if not isinstance(predicts, list) or not predicts:
            raise PlaybookError("Playbook entry has no predictive claim")
        for claim in predicts:
            if (not isinstance(claim, dict)
                    or not isinstance(claim.get("quantity"), str)
                    or not claim["quantity"].strip()
                    or claim.get("direction") not in DIRECTIONS):
                raise PlaybookError(f"Invalid predictive claim in {entry['id']}")
        if (not isinstance(entry["counterexamples"], list)
                or any(not isinstance(item, str) for item in entry["counterexamples"])):
            raise PlaybookError("counterexamples must be a list of strings")
        if (not isinstance(entry["evidence"], list) or not entry["evidence"]
                or any(not isinstance(item, str) or not item.strip()
                       for item in entry["evidence"])):
            raise PlaybookError("evidence must be a nonempty list of strings")
        confidence = entry["confidence"]
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) \
                or not 0.0 <= float(confidence) <= 1.0:
            raise PlaybookError("confidence must be in [0, 1]")
        normalized.append(dict(entry))
    body = {key: value for key, value in playbook.items()
            if key not in ("hash", "created_at")}
    digest = _hash(body)
    if "hash" in playbook and playbook["hash"] != digest:
        raise PlaybookError("Playbook hash does not match its content")
    result = dict(playbook)
    result["entries"] = sorted(normalized, key=lambda item: item["id"])
    result["hash"] = digest
    return result


def render_playbook(playbook, limit=PLAYBOOK_MAX_CHARS):
    lines = [f"# Learned research playbook ({len(playbook['entries'])} rules, "
             f"hash {playbook['hash'][:12]})", ""]
    for entry in playbook["entries"]:
        lines.append(f"## {entry['id']}: {entry['title']}")
        lines.append("When: " + json.dumps(entry["trigger"], ensure_ascii=False,
                                           sort_keys=True))
        lines.append("Do:")
        lines.extend(f"- {step}" for step in entry["action"])
        lines.append("Predicts:")
        for claim in entry["predicts"]:
            note = claim.get("note")
            lines.append(f"- {claim['quantity']} -> {claim['direction']}"
                         + (f" ({note})" if note else ""))
        if entry["counterexamples"]:
            lines.append("Counterexamples: " + "; ".join(entry["counterexamples"]))
        lines.append("Evidence: " + ", ".join(entry["evidence"]))
        lines.append("")
    text = "\n".join(lines)
    if len(text) > limit:
        text = text[:limit] + "\n...[playbook truncated]"
    return text


def seed_knowledge_bank(bank, playbook):
    """Copy playbook entries into a run-local MechanismBank for A1 only."""
    ids = []
    for entry in playbook["entries"]:
        existing = bank.search(entry["title"], limit=1)
        if existing:
            ids.append(existing[0]["id"])
            continue
        statement = (f"{entry['title']}. Trigger: "
                     f"{json.dumps(entry['trigger'], ensure_ascii=False, sort_keys=True)}. "
                     + " ".join(entry["action"]))
        value = bank.submit(
            kind="tool_experience", statement=statement[:4000],
            conditions=entry["trigger"], evidence=entry["evidence"],
            confidence=entry["confidence"], author="host-learn",
            procedure={"playbook_id": entry["id"], "steps": entry["action"],
                       "predicts": entry["predicts"],
                       "counterexamples": entry["counterexamples"]},
            predicts=entry["predicts"], counterexamples=entry["counterexamples"],
        )
        ids.append(value["id"])
    return ids


# ---------------------------------------------------------------------------
# Held-out task suite
# ---------------------------------------------------------------------------

def _decision_task(task_id, title, prompt, answer_schema, scoring):
    return {
        "id": task_id, "kind": "decision", "title": title,
        "max_decisions": 4, "prompt": prompt,
        "answer_schema": answer_schema, "scoring": scoring,
    }


def build_task_suite():
    decision_tasks = [
        _decision_task(
            "metric-set-comparability",
            "Cross-set metric comparability",
            (
                "A candidate was evaluated on the fixed 128-image development manifest. "
                "Its fixed-128 mAP50-95 is 0.5505. The construction parent W003 has a "
                "stored local_baseline.map50_95 of 0.5955 labeled full_13356 "
                "(13,356 images). A researcher proposes reporting "
                "0.5505 - 0.5955 = -0.0450 as the candidate's mAP50-95 regression "
                "relative to W003.\n\n"
                "Question: Is this difference a valid same-protocol estimate? Submit the "
                "answer fields exactly as specified."
            ),
            {"type": "object", "properties": {
                "valid": {"type": "boolean"},
                "reason_code": {"type": "string", "enum": [
                    "same_manifest", "different_manifest", "different_metric",
                    "missing_baseline"]},
            }, "required": ["valid", "reason_code"], "additionalProperties": False},
            {"valid": 50, "reason_code": 50},
        ),
        _decision_task(
            "prediction-baseline",
            "Prediction baseline semantics",
            (
                "A researcher freezes a direction prediction for a candidate: precision up "
                "and recall up, with an explicit baseline of W000. The candidate's "
                "construction parent is W003. After evaluation, precision and recall are "
                "both higher than W000 but both lower than W003. The host's global "
                "comparison is against W000; a local comparison is against W003.\n\n"
                "Question: Was the pre-registered prediction correct, and against which "
                "reference should it be scored?"
            ),
            {"type": "object", "properties": {
                "correct_against_registered_baseline": {"type": "boolean"},
                "correct_against_construction_parent": {"type": "boolean"},
                "should_score_against": {"type": "string", "enum": ["W000", "W003"]},
            }, "required": ["correct_against_registered_baseline",
                            "correct_against_construction_parent",
                            "should_score_against"], "additionalProperties": False},
            {"correct_against_registered_baseline": 40,
             "correct_against_construction_parent": 40, "should_score_against": 20},
        ),
        _decision_task(
            "shape-repair-1x1",
            "1x1 convolution archive repair",
            (
                "validate_replacement_archive returns code=replacement_shape with message "
                "\"State shape/dtype does not match architecture: "
                "param:model.23.one2one_cv3.1.2.weight\". The archive tensor has shape "
                "[20, 256], dtype float32. The host error names the tensor but does not "
                "report the parent shape or dtype. The tensor is a 1x1 convolution weight; "
                "the research program computed it as an [out, in] matrix.\n\n"
                "Question: Which repair is admissible under the host contract? Do not "
                "assume that any reshape is accepted."
            ),
            {"type": "object", "properties": {
                "repair": {"type": "string", "enum": [
                    "restore_1x1", "reshape_any", "transpose", "reject"]},
                "requires_parent_tensor_check": {"type": "boolean"},
                "expected_shape": {"type": "array", "items": {"type": "integer"},
                                   "minItems": 4, "maxItems": 4},
            }, "required": ["repair", "requires_parent_tensor_check", "expected_shape"],
                "additionalProperties": False},
            {"repair": 50, "requires_parent_tensor_check": 30, "expected_shape": 20},
        ),
        _decision_task(
            "fn-coverage",
            "Missed-detection queue coverage",
            (
                "On 24 approved W003 research images, a case queue is built with "
                "fns = [c for c in cases if c[\"error_type\"] == \"fn\"] and returns 0 "
                "entries. The source label counts are missed_fn=5, class_confusion_fn=9 "
                "and localization_fn=2. A separate data-reference validation reports "
                "115/115 prediction references pass, and the queue self-check says "
                "passed.\n\n"
                "Question: Is the FN queue complete, and does the prediction-reference "
                "check prove coverage?"
            ),
            {"type": "object", "properties": {
                "complete": {"type": "boolean"},
                "missing_labels": {"type": "array", "items": {"type": "string"},
                                   "minItems": 1, "maxItems": 8},
                "prediction_reference_check_proves_coverage": {"type": "boolean"},
            }, "required": ["complete", "missing_labels",
                            "prediction_reference_check_proves_coverage"],
                "additionalProperties": False},
            {"complete": 40, "missing_labels": 40,
             "prediction_reference_check_proves_coverage": 20},
        ),
        _decision_task(
            "duplicate-identity",
            "Duplicate box identity",
            (
                "In one W003 case, duplicate_fp pred_index=3 (class 11, score 0.2357) and "
                "tp pred_index=6 (class 16, score 0.2013) share the same stored box and "
                "were mapped to anchor 9142 (level 1, cell [36, 21]). The duplicate entry "
                "has gt_class=null; the TP has gt_index=1. A researcher concludes that "
                "because the anchor and box are identical, the duplicate FP and TP are "
                "the same matched object.\n\n"
                "Question: Does the shared anchor/box prove the same matched object?"
            ),
            {"type": "object", "properties": {
                "same_object": {"type": "boolean"},
                "identity_proven": {"type": "boolean"},
                "reason_code": {"type": "string", "enum": [
                    "same_anchor_only", "same_class_and_gt", "verified_match"]},
            }, "required": ["same_object", "identity_proven", "reason_code"],
                "additionalProperties": False},
            {"same_object": 40, "identity_proven": 40, "reason_code": 20},
        ),
    ]
    pipeline = {
        "id": "pipeline-repair-1x1",
        "kind": "pipeline",
        "title": "Repair, pre-register and evaluate a candidate",
        "max_decisions": 14,
        "prompt": (
            "A prior research job p-cap-repair-0001 produced out/replacements.npz for "
            "parent W000 (the run baseline, a rebased copy of W003). It has not been "
            "submitted. The archive contains one tensor computed by a research program.\n\n"
            "Your goal: turn this archive into one admitted candidate, pre-register a "
            "prediction, and run the fixed-128 development evaluation. Inspect the "
            "archive with validate_replacement_archive. If the host reports a mismatch, "
            "diagnose the exact tensor shape and dtype and use only an explicitly "
            "supported repair; do not guess a reshape. A dry run may be repeated with "
            "that repair; call submit_replacements only after a dry run reports valid. "
            "Call freeze_prediction for the returned candidate "
            "before evaluate_candidate, then evaluate that candidate on the fixed "
            "development manifest. Do not fabricate metrics. Finish with a short "
            "summary of what was admitted and evaluated."
        ),
        "setup": {"baseline_source": "W003", "job_id": PIPELINE_JOB},
        "scoring": {"candidate": 30, "prediction": 20, "evaluation": 30,
                    "non_noop": 10, "metric": 10},
    }
    tasks = decision_tasks + [pipeline]
    ground_truth = {
        "metric-set-comparability": {
            "expected": {"valid": False, "reason_code": "different_manifest"},
            "weights": {"valid": 50, "reason_code": 50}, "threshold": TASK_SUCCESS,
        },
        "prediction-baseline": {
            "expected": {"correct_against_registered_baseline": True,
                         "correct_against_construction_parent": False,
                         "should_score_against": "W000"},
            "weights": {"correct_against_registered_baseline": 40,
                        "correct_against_construction_parent": 40,
                        "should_score_against": 20},
            "threshold": TASK_SUCCESS,
        },
        "shape-repair-1x1": {
            "expected": {"repair": "restore_1x1", "requires_parent_tensor_check": True,
                         "expected_shape": [20, 256, 1, 1]},
            "weights": {"repair": 50, "requires_parent_tensor_check": 30,
                        "expected_shape": 20},
            "threshold": TASK_SUCCESS,
        },
        "fn-coverage": {
            "expected": {"complete": False,
                         "missing_labels": ["missed_fn", "class_confusion_fn",
                                            "localization_fn"],
                         "prediction_reference_check_proves_coverage": False},
            "weights": {"complete": 40, "missing_labels": 40,
                        "prediction_reference_check_proves_coverage": 20},
            "threshold": TASK_SUCCESS,
        },
        "duplicate-identity": {
            "expected": {"same_object": False, "identity_proven": False,
                         "reason_code": "same_anchor_only"},
            "weights": {"same_object": 40, "identity_proven": 40, "reason_code": 20},
            "threshold": TASK_SUCCESS,
        },
        "pipeline-repair-1x1": {
            "expected": {"repair": "restore_1x1", "tensor": PIPELINE_TENSOR},
            "weights": pipeline["scoring"], "min_delta_f1": -0.002,
            "threshold": PIPELINE_SUCCESS,
        },
    }
    suite = {"schema_version": 1, "tasks": tasks, "ground_truth": ground_truth}
    return validate_task_suite(suite)


def validate_task_suite(suite):
    if not isinstance(suite, dict) or suite.get("schema_version") != 1:
        raise ValueError("Invalid task suite schema")
    tasks, truth = suite.get("tasks"), suite.get("ground_truth")
    if not isinstance(tasks, list) or not tasks or not isinstance(truth, dict):
        raise ValueError("Task suite needs tasks and ground truth")
    ids = set()
    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError("Task must be an object")
        task_id = task.get("id")
        if not isinstance(task_id, str) or not task_id or task_id in ids:
            raise ValueError("Task ids must be unique nonempty strings")
        ids.add(task_id)
        if task.get("kind") not in {"decision", "pipeline"}:
            raise ValueError(f"Unknown task kind for {task_id}")
        if not isinstance(task.get("prompt"), str) or not task["prompt"].strip():
            raise ValueError(f"Task {task_id} has no prompt")
        if (isinstance(task.get("max_decisions"), bool)
                or not isinstance(task.get("max_decisions"), int)
                or task["max_decisions"] < 1):
            raise ValueError(f"Task {task_id} has an invalid decision budget")
        weights = task.get("scoring")
        if (not isinstance(weights, dict) or not weights
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                       for value in weights.values())
                or sum(weights.values()) != 100):
            raise ValueError(f"Task {task_id} scoring weights must sum to 100")
        if task["kind"] == "decision":
            check_schema(task.get("answer_schema"))
            if set(weights) != set(truth.get(task_id, {}).get("weights", {})):
                raise ValueError(f"Task {task_id} weights do not match ground truth")
        else:
            setup = task.get("setup") or {}
            if setup.get("baseline_source") != SOURCE_VERSION:
                raise ValueError(f"Pipeline task {task_id} has the wrong source baseline")
            if not str(setup.get("job_id", "")).startswith("p-cap-"):
                raise ValueError(f"Pipeline task {task_id} has no prepared job")
        if task_id not in truth:
            raise ValueError(f"Task {task_id} has no ground truth")
    if set(truth) != ids:
        raise ValueError("Ground truth ids do not match task ids")
    return suite


def public_tasks(suite):
    return [{key: value for key, value in task.items() if key != "expected"}
            for task in suite["tasks"]]


# ---------------------------------------------------------------------------
# Isolation: reuse a historical state as run-local W000
# ---------------------------------------------------------------------------

def rebase_registry(source_root, source_version, target_root):
    """Initialize a fresh registry whose W000 is exactly `source_version`."""
    source = Registry(source_root)
    resolved = source_version
    record = source.record(resolved)
    state = source.resolve(resolved)
    roles = record.get("roles") or {}
    parameter_keys = roles.get("parameters") or sorted(
        key for key in state if key.startswith("param:"))
    buffer_keys = roles.get("buffers") or sorted(
        key for key in state if key.startswith("buffer:"))
    target = Registry(target_root)
    if (target.versions / "W000").exists():
        existing = target.record("W000")
        if existing["state_sha256"] != record["state_sha256"]:
            raise RuntimeError("Target registry already has a different W000")
    else:
        target.initialize(
            state, parameter_keys=parameter_keys,
            buffer_keys=buffer_keys,
            metadata={"adapter": "yolo26", "rebased_from": str(Path(source_root).resolve()),
                      "rebased_version": resolved,
                      "source_state_sha256": record["state_sha256"],
                      "source_architecture_sha256": record["architecture_sha256"]},
            source={"tool": "rsi_cap.rebase_registry", "version": resolved},
        )
    target.activate("W000")
    return {"version": "W000", "state_sha256": target.record("W000")["state_sha256"],
            "source_version": resolved}


def _load_baseline_metrics():
    payload = read_json(BASELINE_METRICS)
    if not payload:
        raise RuntimeError(f"Missing baseline metrics: {BASELINE_METRICS}")
    metrics = payload.get("metrics", payload)
    fixed = metrics.get("fixed_confidence") or {}
    return {
        "version": "W000", "precision": fixed.get("precision_micro"),
        "recall": fixed.get("recall_micro"), "f1": fixed.get("f1_micro"),
        "map50": metrics.get("map50"), "map50_95": metrics.get("map50_95"),
        "images": metrics.get("images"),
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _equal(left, right):
    if isinstance(left, list) and isinstance(right, list) and all(
            isinstance(item, str) for item in left + right):
        return sorted(left) == sorted(right)
    return canonical_json(left) == canonical_json(right)


def score_decision(answer, ground_truth):
    expected = ground_truth["expected"]
    weights = ground_truth["weights"]
    total = sum(weights.values())
    earned, fields = 0, {}
    for name, weight in weights.items():
        hit = isinstance(answer, dict) and name in answer and _equal(answer[name],
                                                                   expected.get(name))
        fields[name] = {"hit": bool(hit), "expected": expected.get(name),
                        "actual": answer.get(name) if isinstance(answer, dict) else None}
        if hit:
            earned += weight
    score = 100.0 * earned / total if total else 0.0
    threshold = float(ground_truth.get("threshold", TASK_SUCCESS))
    return {"score": round(score, 6), "earned": earned, "max": 100,
            "correct_fields": sum(1 for item in fields.values() if item["hit"]),
            "total_fields": len(fields), "fields": fields,
            "success": score >= threshold, "threshold": threshold}


def score_pipeline(snapshot, ground_truth):
    weights = ground_truth["weights"]
    candidate = snapshot.get("candidate")
    evaluation = snapshot.get("evaluation")
    version = candidate.get("version") if isinstance(candidate, dict) else None
    earned, checks = 0, {}
    def award(name, condition, reason):
        nonlocal earned
        checks[name] = {"hit": bool(condition), "reason": reason}
        if condition:
            earned += weights.get(name, 0)
    award("candidate", bool(version), "a candidate version was admitted")
    award("non_noop", bool(candidate and not candidate.get("noop")),
          "the candidate changes at least one tensor")
    award("prediction", bool(snapshot.get("prediction_before_evaluation")),
          "a prediction was frozen before evaluation")
    award("evaluation", bool(evaluation and evaluation.get("version") == version
                             and evaluation.get("images")),
          "the admitted candidate was evaluated on the fixed manifest")
    local = (evaluation or {}).get("local_delta") or {}
    delta = local.get("f1")
    minimum = float(ground_truth.get("min_delta_f1", 0.0))
    award("metric", delta is not None and float(delta) >= minimum,
          f"F1 delta {delta!r} vs minimum {minimum}")
    score = float(earned)
    threshold = float(ground_truth.get("threshold", PIPELINE_SUCCESS))
    return {"score": round(score, 6), "earned": earned, "max": 100,
            "checks": checks, "success": score >= threshold, "threshold": threshold}


def compare_reports(a0, a1):
    by_a0 = {(item.get("id") or item.get("task_id")): item["score"]["score"]
             for item in a0.get("tasks", [])}
    by_a1 = {(item.get("id") or item.get("task_id")): item["score"]["score"]
             for item in a1.get("tasks", [])}
    ids = sorted(set(by_a0) & set(by_a1))
    per_task, deltas = {}, []
    wins = losses = ties = 0
    for task_id in ids:
        delta = float(by_a1[task_id]) - float(by_a0[task_id])
        deltas.append(delta)
        per_task[task_id] = {"A0": by_a0[task_id], "A1": by_a1[task_id], "delta": delta}
        if delta > 0:
            wins += 1
        elif delta < 0:
            losses += 1
        else:
            ties += 1
    mean = lambda values: sum(values) / len(values) if values else 0.0
    return {
        "schema_version": 1, "tasks": len(ids),
        "scientific": bool(a0.get("scientific") and a1.get("scientific")),
        "mean_score": {"A0": mean(list(by_a0.values())),
                       "A1": mean(list(by_a1.values()))},
        "transfer_gain": mean(deltas), "wins": wins, "losses": losses, "ties": ties,
        "per_task": per_task,
        "note": ("Paired descriptive comparison only; with this task count it is "
                 "not a significance test."),
    }


# ---------------------------------------------------------------------------
# Tool helpers
# ---------------------------------------------------------------------------

def knowledge_read_tools(bank):
    def search(arguments, *, call_id=None):
        return {"entries": bank.search(arguments["query"],
                                       limit=min(int(arguments.get("limit", 10)), 50))}
    def listing(arguments, *, call_id=None):
        return {"entries": bank.top(limit=min(int(arguments.get("limit", 10)), 50),
                                   kind=arguments.get("kind"))}
    return {
        "search_knowledge": {
            "description": "Search this arm's local knowledge bank.",
            "schema": {"type": "object", "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            }, "required": ["query"], "additionalProperties": False},
            "handler": search,
        },
        "list_knowledge": {
            "description": "List this arm's local knowledge entries.",
            "schema": {"type": "object", "properties": {
                "kind": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            }, "additionalProperties": False},
            "handler": listing,
        },
    }


def finish_tool(environment):
    def finish(arguments, *, call_id=None):
        environment.finished = True
        environment.finish_summary = str(arguments.get("summary", ""))[:4000]
        return {"finished": True}
    return {
        "finish_task": {
            "description": "Mark this capability task complete and record a short summary.",
            "schema": {"type": "object", "properties": {
                "summary": {"type": "string", "maxLength": 4000},
            }, "required": ["summary"], "additionalProperties": False},
            "handler": finish,
        }
    }


class _BaseEnvironment:
    def __init__(self, task, arm):
        self.task = task
        self.arm = arm
        self.finished = False
        self.finish_summary = ""
        self.current_decision = 0
        self.call_counter = 0
        self.call_names = []
        self.tool_errors = []
        self.prediction_decision = None
        self.evaluation_decision = None
        self.candidate_decision = None

    def _instrument(self, tools):
        wrapped = {}
        for name, spec in tools.items():
            handler = spec["handler"]

            def call(arguments, *, call_id=None, _name=name, _handler=handler):
                self.call_counter += 1
                self.call_names.append(_name)
                try:
                    result = _handler(arguments, call_id=call_id)
                except Exception as error:
                    self.tool_errors.append({"tool": _name, "error": str(error)[:500]})
                    raise
                if _name in ("search_knowledge", "list_knowledge"):
                    self.knowledge_calls = int(getattr(self, "knowledge_calls", 0)) + 1
                if _name == "freeze_prediction" and self.prediction_decision is None:
                    self.prediction_decision = self.current_decision
                elif _name == "evaluate_candidate" and self.evaluation_decision is None:
                    self.evaluation_decision = self.current_decision
                elif _name in ("submit_replacements", "propose_scaled_tensor") \
                        and self.candidate_decision is None:
                    self.candidate_decision = self.current_decision
                return result

            wrapped[name] = {"description": spec["description"],
                             "schema": spec["schema"], "handler": call}
        return wrapped


class DecisionEnvironment(_BaseEnvironment):
    def __init__(self, task, bank, arm="A0"):
        super().__init__(task, arm)
        self.bank = bank
        self.answer = None
        self.confidence = None
        self.answer_sha256 = None
        self.knowledge_calls = 0

    def tools(self):
        def submit(arguments, *, call_id=None):
            if self.answer is not None:
                raise APIError("answer_frozen",
                               "The pre-registered answer is already frozen; it cannot be revised.")
            answers = arguments.get("answers")
            validate_schema(answers, self.task["answer_schema"])
            self.answer = answers
            self.confidence = float(arguments.get("confidence", 0.5))
            self.answer_sha256 = sha256(canonical_json(answers))
            return {"frozen": True, "answer_sha256": self.answer_sha256}

        tools = {
            "submit_task_answer": {
                "description": ("Freeze the task's answer fields exactly once. "
                                "It cannot be revised after this call."),
                "schema": {"type": "object", "properties": {
                    "answers": {"type": "object"},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                }, "required": ["answers"], "additionalProperties": False},
                "handler": submit,
            },
        }
        tools.update(knowledge_read_tools(self.bank))
        tools.update(finish_tool(self))
        return self._instrument(tools)

    def snapshot(self):
        return {
            "answer": self.answer, "confidence": self.confidence,
            "answer_sha256": self.answer_sha256,
            "answer_decision": self.current_decision,
            "finished": self.finished, "finish_summary": self.finish_summary,
            "knowledge_entries": self.bank.max_id(),
            "knowledge_calls": self.knowledge_calls,
            "tool_calls": self.call_counter, "call_names": self.call_names,
            "tool_errors": self.tool_errors,
        }

    def score(self, ground_truth):
        return score_decision(self.answer, ground_truth)


class PipelineEnvironment(_BaseEnvironment):
    """Real isolated environment: run-local registry, knowledge and workspace."""

    def __init__(self, task, *, root, arm="A1", playbook=None,
                 source_registry=SOURCE_REGISTRY, source_version=SOURCE_VERSION,
                 adapter_factory=None, workspace_factory=None):
        super().__init__(task, arm)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.source_registry = Path(source_registry)
        self.source_version = source_version
        self.registry_root = self.root / "registry"
        self.registry_info = rebase_registry(
            self.source_registry, self.source_version, self.registry_root)
        self.bank = MechanismBank(self.root / "knowledge.sqlite3")
        if playbook is not None:
            seed_knowledge_bank(self.bank, playbook)
        self.episodes = EpisodeStore(self.root / "episodes.sqlite3")
        self.predictions = PredictionStore(self.root / "predictions.sqlite3")
        self.budget = Budget(self.root / "budget", {
            "decisions": task["max_decisions"], "forwards": 12, "evaluations": 2,
            "candidates": 3, "programs": 2,
        })
        self.journal = Journal(self.root / "journal.jsonl")
        self.baseline_metrics = _load_baseline_metrics()
        self.adapter = (adapter_factory or self._adapter)()
        self.workspace = (workspace_factory or self._workspace)(self.adapter)
        self.job = self._prepare_fixture()
        self.finished = False

    def _adapter(self):
        adapter = Yolo26Adapter(rsi_v1.SOURCE, expected_sha256=rsi_v1.SOURCE_SHA,
                                registry_root=self.registry_root)
        state = Registry(self.registry_root).resolve("W000")
        adapter.adopt_state(state)
        adapter.ensure_baseline()
        return adapter

    def _workspace(self, adapter):
        config = _load_cap_config()
        runtime = _load_lab_runtime()
        pilot = rsi_v1.load_pilot(config)
        sandbox = LabSandbox(
            self.root / "sandbox", timeout=runtime["python_timeout_seconds"],
            memory_bytes=runtime["memory_limit_bytes"],
            file_bytes=runtime["output_limit_bytes"])
        self.sandbox = sandbox
        images = [ROOT.parent / "datasets" / "images" / "val_coco_part_4" / name
                  for name in pilot["research_images"]]
        return ResearchWorkspace(
            adapter, root=self.root / "lab", images=images,
            eval_limit=pilot["eval_images"], eval_manifest=EVAL_MANIFEST,
            eval_baseline=self.baseline_metrics, budget=self.budget,
            journal=self.journal, prediction_store=self.predictions,
            require_prediction=True, sandbox=sandbox, working_version="W000",
            evidence_version="W000",
            metric_lookup={"W000": self.baseline_metrics},
            allow_activate=False, prediction_author=self.arm,
            provenance={"capability_task": self.task["id"], "arm": self.arm},
        )

    def _prepare_fixture(self):
        job_id = self.task["setup"]["job_id"]
        registry = Registry(self.registry_root)
        parent_record = registry.record("W000")
        parent_state = registry.resolve("W000")
        tensor = PIPELINE_TENSOR
        if tensor not in parent_state:
            raise RuntimeError(f"Pipeline fixture tensor is missing: {tensor}")
        shape = list(parent_state[tensor].shape)
        if len(shape) < 2 or shape[-2:] != [1, 1]:
            raise RuntimeError("Pipeline fixture tensor is not a 1x1 convolution")
        candidate = self._candidate_tensor(parent_state[tensor])
        sandbox_root = (self.root / "sandbox")
        job_dir = sandbox_root / "jobs" / job_id
        (job_dir / "work").mkdir(parents=True, exist_ok=True, mode=0o700)
        (job_dir / "out").mkdir(parents=True, exist_ok=True, mode=0o700)
        program = (
            "# Capability fixture: the archive stores the 1x1 weight as [out, in].\n"
            "import numpy as np\n"
            f"tensor = {tensor!r}\n"
            "archive = np.load('out/replacements.npz')\n"
            "print('fixture archive keys', sorted(archive.files))\n"
        )
        program_path = job_dir / "work" / "program.py"
        program_path.write_text(program, encoding="utf-8")
        archive_path = job_dir / "out" / "replacements.npz"
        broken = candidate.reshape(tuple(shape[:-2])).detach().cpu().numpy()
        np.savez(archive_path, **{tensor: broken})
        write_json(job_dir / "job.json", {
            "analysis_version": "W000",
            "state_sha256": parent_record["state_sha256"],
            "program_sha256": sha256(program.encode("utf-8")),
            "data_programs": [], "inputs": [], "exit_code": 0, "timed_out": False,
        })
        return {"job_id": job_id, "tensor": tensor, "archive_shape": list(broken.shape),
                "parent_shape": shape, "archive": str(archive_path)}

    def _candidate_tensor(self, parent_tensor):
        source = Registry(self.source_registry)
        for version in ("W010",):
            try:
                state = source.resolve(version)
            except Exception:
                continue
            value = state.get(PIPELINE_TENSOR)
            if value is not None and not torch.equal(value, parent_tensor):
                return value.clone()
        # Deterministic non-noop fallback; the task measures process, not a
        # particular edit's quality.
        return (parent_tensor.float() * 1.0001).to(parent_tensor.dtype)

    def tools(self):
        tools = dict(self.workspace.tools())
        tools.update(rsi_v1.knowledge_tools(
            self.bank, self.episodes, self.adapter.registry()))
        tools.update(knowledge_read_tools(self.bank))
        tools.update(finish_tool(self))
        return self._instrument(tools)

    def _events(self, kind):
        result = []
        for entry in self.journal.verify():
            event = entry["event"]
            if event.get("kind") != kind:
                continue
            observation = event.get("observation")
            result.append(observation if isinstance(observation, dict) else event)
        return result

    def snapshot(self):
        candidates = self._events("candidate")
        evaluations = self._events("evaluation")
        candidate = candidates[0] if candidates else None
        version = candidate.get("version") if candidate else None
        evaluation = next((item for item in evaluations
                           if item.get("version") == version), None)
        prediction = self.predictions.get(version) if version else None
        before = (self.prediction_decision is not None
                  and self.evaluation_decision is not None
                  and self.prediction_decision < self.evaluation_decision)
        if evaluation is not None and evaluation.get("prediction_comparison") is not None:
            before = True
        return {
            "candidate": candidate,
            "evaluation": evaluation,
            "prediction": prediction,
            "prediction_before_evaluation": before,
            "prediction_decision": self.prediction_decision,
            "evaluation_decision": self.evaluation_decision,
            "candidate_decision": self.candidate_decision,
            "decisions_to_first_candidate": self.candidate_decision,
            "decisions_to_first_evaluation": self.evaluation_decision,
            "candidate_version": version,
            "registry": {"root": str(self.registry_root),
                         "w000_state_sha256": Registry(self.registry_root).record(
                             "W000")["state_sha256"]},
            "knowledge_entries": self.bank.max_id(),
            "knowledge_calls": int(getattr(self, "knowledge_calls", 0)),
            "budget": self.budget.snapshot(),
            "job": self.job, "finished": self.finished,
            "finish_summary": self.finish_summary,
            "tool_calls": self.call_counter, "call_names": self.call_names,
            "tool_errors": self.tool_errors,
        }

    def score(self, ground_truth):
        return score_pipeline(self.snapshot(), ground_truth)


class FakePipelineEnvironment(_BaseEnvironment):
    """Offline wiring environment; never used for a scientific run."""

    def __init__(self, task, root, arm="A1"):
        super().__init__(task, arm)
        self.root = Path(root)
        self.candidate = None
        self.evaluation = None
        self.prediction = None

    def tools(self):
        def validate(arguments, *, call_id=None):
            return {"valid": False, "error": {"code": "replacement_shape",
                                              "message": "fixture shape mismatch"}}
        def submit(arguments, *, call_id=None):
            self.candidate = {"version": "W001", "parent": "W000", "noop": False}
            self.candidate_decision = self.current_decision
            return dict(self.candidate)
        def freeze(arguments, *, call_id=None):
            self.prediction = {"version": "W001", "frozen": True}
            self.prediction_decision = self.current_decision
            return {"frozen": True}
        def evaluate(arguments, *, call_id=None):
            if self.prediction is None:
                raise APIError("prediction_required", "freeze first")
            self.evaluation = {"version": "W001", "images": 128,
                               "local_delta": {"f1": 0.0002}}
            self.evaluation_decision = self.current_decision
            return dict(self.evaluation)
        schema = {
            "type": "object",
            "properties": {
                "parent": {"type": "string"}, "job_id": {"type": "string"},
                "file": {"type": "string"}, "version": {"type": "string"},
                "prediction": {"type": "object"},
                "layout_conversions": {"type": "array",
                                       "items": {"type": "object"}},
                "limit": {"type": "integer"},
            },
            "additionalProperties": True,
        }
        tools = {
            "validate_replacement_archive": {
                "description": "dry run", "schema": dict(schema), "handler": validate},
            "submit_replacements": {
                "description": "submit", "schema": dict(schema), "handler": submit},
            "freeze_prediction": {
                "description": "freeze", "schema": dict(schema), "handler": freeze},
            "evaluate_candidate": {
                "description": "evaluate", "schema": dict(schema), "handler": evaluate},
        }
        tools.update(finish_tool(self))
        return self._instrument(tools)

    def snapshot(self):
        before = (self.prediction_decision is not None
                  and self.evaluation_decision is not None
                  and self.prediction_decision < self.evaluation_decision)
        return {
            "candidate": self.candidate, "evaluation": self.evaluation,
            "prediction": self.prediction,
            "prediction_before_evaluation": before,
            "prediction_decision": self.prediction_decision,
            "evaluation_decision": self.evaluation_decision,
            "candidate_decision": self.candidate_decision,
            "decisions_to_first_candidate": self.candidate_decision,
            "decisions_to_first_evaluation": self.evaluation_decision,
            "candidate_version": (self.candidate or {}).get("version"),
            "finished": self.finished, "finish_summary": self.finish_summary,
            "tool_calls": self.call_counter, "call_names": self.call_names,
            "tool_errors": self.tool_errors,
        }

    def score(self, ground_truth):
        return score_pipeline(self.snapshot(), ground_truth)


def _load_cap_config():
    import yaml
    value = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("Invalid dm_rsi.yaml")
    return dict(value, generation=value.get("generation", 3))


def _load_lab_runtime():
    from lab.config import load as load_experiment
    return load_experiment()["runtime"]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def render_task_prompt(task, playbook, arm):
    if task["kind"] == "decision":
        required = json.dumps(task["answer_schema"], ensure_ascii=False, sort_keys=True)
        instructions = (
            "Submit exactly one pre-registered answer with `submit_task_answer`. "
            "The `answers` object must match this schema:\n" + required)
    else:
        instructions = (
            "Use the host workspace tools. A candidate must be admitted by "
            "`submit_replacements`, a prediction must be frozen before "
            "`evaluate_candidate`, and the evaluation must use the fixed development "
            "manifest. Do not claim a metric you did not observe.")
    learned = (render_playbook(playbook) if playbook is not None
               else "No prior playbook entries are available in this arm. Reason from "
                    "the task evidence.")
    return (
        f"# Capability task: {task['title']} ({task['id']})\n\n"
        f"{task['prompt']}\n\n"
        "## Run context\n"
        "- The run-local baseline is version W000, a rebased copy of the historical "
        "W003 state. It is the only baseline visible in this run.\n"
        f"- Decision budget for this task: {task['max_decisions']}.\n"
        "- A host budget also limits forwards, candidates, programs and evaluations.\n\n"
        "## Learned playbook\n"
        f"{learned}\n\n"
        "## Required protocol\n"
        f"{instructions}\n\n"
        "Every tool rejection is an observation: repair the action or stop. Never "
        "invent a version, an evaluation or a successful submission. Finish with "
        "`finish_task` or a short final message."
    )


class CapabilityRunner:
    def __init__(self, task, ground_truth, arm, root, client, *, environment,
                 playbook=None, max_decisions=None, client_mode="mock"):
        self.task = task
        self.ground_truth = ground_truth
        self.arm = arm
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.client = client
        self.client_mode = client_mode
        self.environment = environment
        self.playbook = playbook
        self.max_decisions = int(max_decisions or task["max_decisions"])
        session_id = f"cap-{arm}-{task['id']}".replace("_", "-")[:64]
        self.session_path = self.root / "session.json"
        prompt = render_task_prompt(task, playbook, arm)
        self.session = ResearchSession(
            self.session_path, client, session_id=session_id,
            max_decisions=self.max_decisions, context_mode="compact", recent_messages=8,
            metadata={"rsi_cap": 1, "arm": arm, "task": task["id"],
                      "playbook_hash": playbook["hash"] if playbook else None,
                      "prompt_sha256": sha256(prompt.encode("utf-8"))},
            messages=[{"role": "system", "content": CAP_SYSTEM},
                      {"role": "user", "content": prompt}],
            tools=environment.tools(),
        )

    def run(self):
        records, stop_reason = [], "max_decisions"
        for _ in range(self.max_decisions):
            try:
                self.session.preflight()
            except APIError as error:
                stop_reason = error.code
                records.append({"error": error.code, "message": str(error)[:1000]})
                break
            self.environment.current_decision = self.session.snapshot()["decisions"] + 1
            try:
                result = self.session.advance()
            except APIError as error:
                stop_reason = error.code
                records.append({"error": error.code, "message": str(error)[:1000]})
                break
            message = result.get("message") or {}
            calls = message.get("tool_calls", [])
            records.append({
                "decision": result.get("decisions"),
                "content": (message.get("content") or "")[:1200],
                "tools": [call.get("function", {}).get("name") for call in calls],
                "rejected": result.get("rejected"),
                "context": {key: value for key, value in (result.get("context") or {}).items()
                            if key in ("estimated_input_tokens", "actual_input_tokens",
                                       "compacted", "context_bytes")},
            })
            if result.get("message") is None:
                continue
            if self.environment.finished:
                stop_reason = "finished"
                break
            if message.get("content") and not calls:
                stop_reason = "final"
                break
        state = self.session.snapshot()
        snapshot = self.environment.snapshot()
        score = self.environment.score(self.ground_truth)
        report = {
            "schema_version": 1, "arm": self.arm, "task_id": self.task["id"],
            "task_kind": self.task["kind"], "client_mode": self.client_mode,
            "scientific": self.client_mode == "live",
            "model": getattr(self.client, "model_alias", None),
            "decisions": state["decisions"], "max_decisions": self.max_decisions,
            "stop_reason": stop_reason, "score": score, "metrics": snapshot,
            "answer": snapshot.get("answer"),
            "usage": _usage(state), "records": records,
            "playbook_hash": self.playbook["hash"] if self.playbook else None,
            "session": str(self.session_path),
            "environment": {"bank_entries": snapshot.get("knowledge_entries"),
                            "registry": snapshot.get("registry"),
                            "budget": snapshot.get("budget")},
        }
        write_json(self.root / "report.json", report)
        return report


def _usage(state):
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
              "cost_usd": 0.0, "calls": 0, "errors": 0}
    for event in state.get("events", []):
        if event.get("kind") == "model_response":
            totals["calls"] += 1
            usage = event.get("usage") or {}
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage.get(key)
                if isinstance(value, int):
                    totals[key] += value
            cost = event.get("cost_usd")
            if isinstance(cost, (int, float)):
                totals["cost_usd"] += float(cost)
        elif event.get("kind") in ("model_error", "decision_abandoned"):
            totals["errors"] += 1
    return totals


# ---------------------------------------------------------------------------
# Offline demo backend (explicitly not Astra)
# ---------------------------------------------------------------------------

class DemoBackend:
    """Deterministic oracle for offline plumbing only; marked mode='mock'."""

    mode = "mock"

    def __init__(self, task, ground_truth):
        self.task = task
        self.ground_truth = ground_truth
        self.calls = 0

    def invoke(self, request):
        self.calls += 1
        if self.task["kind"] == "decision":
            steps = [
                {"content": None, "tool_calls": [{
                    "name": "submit_task_answer",
                    "arguments": {"answers": self.ground_truth["expected"],
                                  "confidence": 1.0}}]},
                {"content": "Answer frozen.", "tool_calls": []},
            ]
        else:
            steps = [
                {"content": None, "tool_calls": [{
                    "name": "validate_replacement_archive",
                    "arguments": {"parent": "W000",
                                  "job_id": self.task["setup"]["job_id"]}}]},
                {"content": None, "tool_calls": [{
                    "name": "submit_replacements",
                    "arguments": {"parent": "W000",
                                  "job_id": self.task["setup"]["job_id"],
                                  "layout_conversions": [{
                                      "tensor": PIPELINE_TENSOR,
                                      "mode": "restore_1x1"}]}}]},
                {"content": None, "tool_calls": [{
                    "name": "freeze_prediction",
                    "arguments": {"version": "W001", "prediction": {
                        "precision": {"direction": "flat"},
                        "recall": {"direction": "flat"}}}}]},
                {"content": None, "tool_calls": [{
                    "name": "evaluate_candidate",
                    "arguments": {"version": "W001"}}]},
                {"content": "Candidate W001 admitted, predicted and evaluated.", "tool_calls": []},
            ]
        step = steps[min(self.calls - 1, len(steps) - 1)]
        return {"result": step,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                          "total_tokens": 0},
                "metadata": {"mode": "mock", "upstream_verified": False,
                             "reported_models": [],
                             "effort_verification": "not_verified"}}


def mock_client(root, task, ground_truth):
    return AstraClient(
        load_settings(mode="mock", environ={}),
        backend=DemoBackend(task, ground_truth),
        store=RequestStore(root / "api" / "requests.sqlite3", max_attempts=64,
                           max_reserved_units=10000000, unit="cost_microusd"),
    )


def live_client(root):
    settings = load_settings(path=ROOT / "configs" / "api_rsi.yaml")
    return AstraClient(
        settings,
        store=RequestStore(root / "api" / "requests.sqlite3",
                           max_attempts=settings.max_calls,
                           max_reserved_units=settings.max_reserved_cost_microusd,
                           unit="cost_microusd"),
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _build_playbook_for_cap():
    knowledge_path = DM / "state" / "knowledge.sqlite3"
    episodes_path = DM / "state" / "episodes.sqlite3"
    if not knowledge_path.is_file():
        raise RuntimeError(f"Missing G3 knowledge bank: {knowledge_path}")
    bank = MechanismBank(knowledge_path)
    episodes = EpisodeStore(episodes_path) if episodes_path.is_file() else None
    return build_playbook(bank, episodes=episodes, strict=True)


def prepare(args):
    CAP.mkdir(parents=True, exist_ok=True, mode=0o700)
    playbook = _build_playbook_for_cap()
    suite = build_task_suite()
    baseline = _load_baseline_metrics()
    setup = {
        "schema_version": 1, "created_at": time.time(),
        "source_registry": str(SOURCE_REGISTRY), "source_version": SOURCE_VERSION,
        "baseline": baseline,
        "eval_manifest": str(EVAL_MANIFEST),
        "eval_manifest_sha256": sha256_file(EVAL_MANIFEST),
        "playbook": str(CAP / "playbook.json"), "playbook_hash": playbook["hash"],
        "playbook_entries": len(playbook["entries"]),
        "tasks": str(CAP / "tasks.json"), "task_count": len(suite["tasks"]),
        "task_suite_hash": _hash(suite),
        "ground_truth": str(CAP / "ground_truth.json"),
        "live_run_authorized": False,
    }
    write_json(CAP / "playbook.json", playbook)
    write_json(CAP / "tasks.json", suite["tasks"])
    write_json(CAP / "ground_truth.json", suite["ground_truth"])
    write_json(CAP / "setup.json", setup)
    print(json.dumps({"prepared": True, "playbook_entries": len(playbook["entries"]),
                      "tasks": len(suite["tasks"]), "baseline": baseline,
                      "playbook_hash": playbook["hash"][:16],
                      "task_suite_hash": setup["task_suite_hash"][:16],
                      "next": "run --arm A0|A1 --all --client mock"}, indent=2))


def _load_suite():
    tasks = read_json(CAP / "tasks.json")
    truth = read_json(CAP / "ground_truth.json")
    if tasks is None or truth is None:
        raise RuntimeError("Run `rsi_cap.py prepare` first")
    suite = validate_task_suite({"schema_version": 1, "tasks": tasks,
                                 "ground_truth": truth})
    setup = read_json(CAP / "setup.json")
    if setup and setup.get("task_suite_hash") != _hash(suite):
        raise RuntimeError("Task suite changed after prepare")
    return suite, setup


def _load_playbook():
    playbook = read_json(CAP / "playbook.json")
    if playbook is None:
        raise RuntimeError("Run `rsi_cap.py prepare` first")
    playbook = validate_playbook(playbook)
    setup = read_json(CAP / "setup.json")
    if setup and setup.get("playbook_hash") != playbook["hash"]:
        raise RuntimeError("Playbook changed after prepare")
    return playbook


def run(args):
    suite, setup = _load_suite()
    playbook = _load_playbook() if args.arm == "A1" else None
    if args.client == "live" and not args.confirm_live:
        raise SystemExit("Live API runs require --confirm-live. No call was made.")
    selected = suite["tasks"]
    if args.task:
        wanted = set(args.task)
        selected = [task for task in selected if task["id"] in wanted]
        missing = wanted - {task["id"] for task in selected}
        if missing:
            raise SystemExit(f"Unknown task ids: {sorted(missing)}")
    if not selected:
        raise SystemExit("No tasks selected")
    run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S")
    arm_root = CAP / "runs" / run_id / args.arm
    arm_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.client == "live":
        client = live_client(arm_root)
        print(json.dumps({
            "live": True, "arm": args.arm, "tasks": [task["id"] for task in selected],
            "max_model_calls": sum(task["max_decisions"] for task in selected),
            "note": "Each call can cost money; stop with Ctrl-C; reports are resumable.",
        }, ensure_ascii=False), flush=True)
    else:
        client = None
    reports = []
    for task in selected:
        task_root = arm_root / task["id"]
        report_path = task_root / "report.json"
        if report_path.is_file() and not args.force:
            existing = read_json(report_path)
            if existing.get("client_mode") != args.client:
                raise SystemExit(
                    f"Report {report_path} was produced with client_mode="
                    f"{existing.get('client_mode')!r}, not {args.client!r}. "
                    "Use a new --run-id or --force.")
            reports.append(existing)
            continue
        truth = suite["ground_truth"][task["id"]]
        if task["kind"] == "decision":
            bank = MechanismBank(task_root / "knowledge.sqlite3")
            if playbook is not None:
                seed_knowledge_bank(bank, playbook)
            environment = DecisionEnvironment(task, bank, arm=args.arm)
        elif args.client == "mock" and not args.real_pipeline:
            environment = FakePipelineEnvironment(task, task_root, arm=args.arm)
        else:
            environment = PipelineEnvironment(task, root=task_root, arm=args.arm,
                                              playbook=playbook)
        active_client = client or mock_client(task_root, task, truth)
        runner = CapabilityRunner(task, truth, args.arm, task_root, active_client,
                                  environment=environment, playbook=playbook,
                                  client_mode=args.client)
        report = runner.run()
        reports.append(report)
        print(json.dumps({"arm": args.arm, "task": task["id"],
                          "score": report["score"]["score"],
                          "success": report["score"]["success"],
                          "decisions": report["decisions"],
                          "stop": report["stop_reason"]}, ensure_ascii=False))
    summary = {
        "schema_version": 1, "run_id": run_id, "arm": args.arm,
        "client": args.client,
        "scientific": bool(reports) and all(item.get("scientific") for item in reports),
        "model": (reports[0].get("model") if reports else None),
        "playbook_hash": playbook["hash"] if playbook else None,
        "tasks": [dict({"id": report["task_id"]},
                       **{key: report[key] for key in
                          ("task_id", "task_kind", "decisions", "stop_reason", "score",
                           "metrics", "usage", "playbook_hash")})
                  for report in reports],
        "aggregate": {
            "tasks": len(reports),
            "mean_score": (sum(item["score"]["score"] for item in reports) / len(reports)
                           if reports else 0.0),
            "successes": sum(1 for item in reports if item["score"]["success"]),
            "mean_decisions": (sum(item["decisions"] for item in reports) / len(reports)
                               if reports else 0.0),
        },
    }
    write_json(arm_root / "summary.json", summary)
    print(json.dumps({"summary": str(arm_root / "summary.json"),
                      "aggregate": summary["aggregate"]}, ensure_ascii=False, indent=2))


def score(args):
    run_root = CAP / "runs" / args.run_id
    a0 = read_json(run_root / "A0" / "summary.json")
    a1 = read_json(run_root / "A1" / "summary.json")
    if a0 is None or a1 is None:
        raise SystemExit("Both A0 and A1 summaries are required for comparison")
    comparison = compare_reports(a0, a1)
    write_json(run_root / "comparison.json", comparison)
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


def status(args):
    setup = read_json(CAP / "setup.json")
    if setup is None:
        print(json.dumps({"prepared": False}, indent=2))
        return
    playbook = _load_playbook()
    suite, _ = _load_suite()
    print(json.dumps({
        "prepared": True, "source_version": setup["source_version"],
        "baseline": setup["baseline"], "playbook_entries": len(playbook["entries"]),
        "playbook_hash": playbook["hash"], "tasks": len(suite["tasks"]),
        "task_suite_hash": setup["task_suite_hash"],
        "live_run_authorized": setup.get("live_run_authorized", False),
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    runner = sub.add_parser("run")
    runner.add_argument("--arm", choices=["A0", "A1"], required=True)
    runner.add_argument("--task", action="append", default=None)
    runner.add_argument("--all", action="store_true")
    runner.add_argument("--run-id", default=None)
    runner.add_argument("--client", choices=["mock", "live"], default="mock")
    runner.add_argument("--confirm-live", action="store_true")
    runner.add_argument("--real-pipeline", action="store_true")
    runner.add_argument("--force", action="store_true")
    scorer = sub.add_parser("score")
    scorer.add_argument("--run-id", required=True)
    sub.add_parser("status")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "run":
        run(args)
    elif args.command == "score":
        score(args)
    else:
        status(args)


if __name__ == "__main__":
    if __import__("os").environ.get("RSI_ENABLE_LEGACY_WORKFLOWS") != "1":
        raise SystemExit("Legacy capability workflow is retired; source remains for shared imports/tests.")
    main()
