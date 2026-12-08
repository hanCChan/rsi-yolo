"""Dynamic model population and host-validated generation plans."""

import json
from pathlib import Path
import time


ALLOWED_TRACKS = {"open", "internal_mechanism", "independent", "counterfactual"}


def population(registry, metric_lookup):
    lookup = metric_lookup if callable(metric_lookup) else (
        lambda version: (metric_lookup or {}).get(version))
    baseline = lookup("W000") or {}
    members = []
    for path in sorted(registry.versions.glob("W*")):
        if not (path / "record.json").is_file():
            continue
        record = registry.record(path.name)
        metrics = lookup(path.name) or {}
        improved = (metrics.get("precision") is not None
                    and metrics.get("recall") is not None
                    and baseline.get("precision") is not None
                    and baseline.get("recall") is not None
                    and metrics["precision"] > baseline["precision"]
                    and metrics["recall"] > baseline["recall"])
        regression = (metrics.get("map50_95") is not None
                      and baseline.get("map50_95") is not None
                      and metrics["map50_95"] < baseline["map50_95"])
        members.append({
            "version": record["id"], "kind": record["kind"],
            "parents": [parent["id"] for parent in record["parents"]],
            "operation": record["metadata"].get("operation"),
            "tensor": record["metadata"].get("tensor"),
            "factor": record["metadata"].get("factor"),
            "evaluated": bool(metrics),
            "metrics": {key: metrics.get(key) for key in
                        ("precision", "recall", "f1", "map50", "map50_95")},
            "improved_global": improved,
            "map50_95_regression": regression,
            "noop": record["noop"],
        })
    return members


def validate_plan(plan, members, *, workers, data_view_ids=()):
    if not isinstance(plan, dict):
        raise ValueError("plan must be an object")
    required = {"generation", "workers", "parents", "tracks", "rationale"}
    if not required <= set(plan):
        raise ValueError("plan is missing required fields")
    if plan["workers"] != workers or len(plan["parents"]) != workers \
            or len(plan["tracks"]) != workers:
        raise ValueError("plan must define exactly one parent and track per worker")
    if any(track not in ALLOWED_TRACKS for track in plan["tracks"]):
        raise ValueError("plan contains an unknown track")
    known = {member["version"]: member for member in members}
    for parent in plan["parents"]:
        if parent not in known:
            raise ValueError(f"unknown parent version: {parent}")
        if not known[parent]["evaluated"]:
            raise ValueError(f"parent has no real evaluation: {parent}")
    improved = [member["version"] for member in members
                if member["improved_global"] and member["version"] != "W000"]
    if improved and all(parent == "W000" for parent in plan["parents"]):
        raise ValueError(
            "an improved evaluated version exists; the plan must continue from at "
            "least one non-baseline parent or explicitly justify why not"
        )
    view_id = plan.get("data_view")
    if view_id is not None and view_id not in data_view_ids:
        raise ValueError("unknown data view id")
    if not isinstance(plan.get("rationale"), str) or not plan["rationale"].strip():
        raise ValueError("plan needs a written rationale")
    return plan


def validate_dm_plan(plan, members, *, workers=4, data_view_ids=()):
    """Validate a multi-track DM-RSI generation plan."""
    if not isinstance(plan, dict):
        raise ValueError("plan must be an object")
    required = {"generation", "tracks", "assignments", "rationale"}
    if not required <= set(plan):
        raise ValueError("plan is missing required fields")
    known = {member["version"]: member for member in members}
    improved = [member["version"] for member in members
                if member["improved_global"] and member["version"] != "W000"]
    tracks = plan.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        raise ValueError("plan needs at least one track")
    track_ids = []
    for track in tracks:
        if not isinstance(track, dict):
            raise ValueError("each track must be an object")
        if not {"id", "target", "focus", "rationale"} <= set(track):
            raise ValueError("track is missing id/target/focus/rationale")
        if track["id"] in track_ids:
            raise ValueError("duplicate track id")
        track_ids.append(track["id"])
        target = track["target"]
        if target not in known:
            raise ValueError(f"unknown target version: {target}")
        if not known[target]["evaluated"]:
            raise ValueError(f"target has no real evaluation: {target}")
        if not isinstance(track["focus"], str) or not track["focus"].strip():
            raise ValueError("track needs a written focus")
        if not isinstance(track["rationale"], str) or not track["rationale"].strip():
            raise ValueError("track needs a written rationale")
        if track.get("mode", "A") not in {"A", "B", "C"}:
            raise ValueError("track mode must be A, B or C")
        if improved and target == "W000" and not track.get("control", False):
            raise ValueError(
                "an improved evaluated version exists; choose it as target or mark "
                "this track as an explicit control with `control: true`"
            )
        view_id = track.get("data_view")
        if view_id is not None and view_id not in data_view_ids:
            raise ValueError("unknown data view id")
    assignments = plan.get("assignments")
    if not isinstance(assignments, dict) or not assignments:
        raise ValueError("plan needs expert assignments")
    if set(assignments.values()) - set(track_ids):
        raise ValueError("assignment references an unknown track")
    assigned_tracks = set(assignments.values())
    if assigned_tracks != set(track_ids):
        raise ValueError("every track must have at least one assigned expert")
    if not isinstance(plan["rationale"], str) or not plan["rationale"].strip():
        raise ValueError("plan needs a written rationale")
    if plan.get("workers", workers) != workers:
        raise ValueError(f"DM-RSI needs exactly {workers} experts")
    return plan



def save_plan(path, plan):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload = dict(plan)
    payload["created"] = time.time()
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True),
                         encoding="utf-8")
    temporary.replace(path)
    return payload


def load_plan(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
