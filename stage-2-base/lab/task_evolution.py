"""Task-first business optimization using the existing version registry and evaluator.

The development population is available for fitting. No holdout is read, no
threshold or matching rule is changed, and no candidate is auto-activated.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import secrets
import time

from astra_api.errors import APIError
from kernel.common import atomic_json, read_json, sha256_file
from . import business
from .error_atlas import ErrorAtlas, build, ensure
from .paired_feedback import compare_cases

METRICS = ("precision", "recall", "f1", "tp", "fp", "fn")
CHANGES = ("repaired_fn", "broken_tp", "new_fp", "removed_fp")


def counts(cases):
    tally = Counter()
    for row in cases:
        tally.update({key: int(row["metric_contribution"].get(key, 0))
                      for key in ("tp", "fp", "fn")})
    return business._rates(tally["tp"], tally["fp"], tally["fn"])


def fixed_screen(development, fast_names, size=512):
    """Fixed deterministic development screen; never chooses examples per candidate."""
    fast = set(fast_names)
    ordered = sorted(set(development) - fast,
                     key=lambda name: (hashlib.sha256(("task-v1:" + name).encode()).hexdigest(), name))
    return ordered[:min(size, len(ordered))]


def eligible(metrics, baseline):
    """Compare unrounded business rates on exactly the same fixed population."""
    return (metrics["precision"] >= baseline["precision"]
            and metrics["recall"] > baseline["recall"])


def compact_evaluation(value, *, include_classes=True):
    result = {key: value[key] for key in ("version", "parent", "state_sha256",
              "evaluation_set", "business_delta", "job_id", "scope", "seconds", "weights_file")
              if key in value}
    metric = value.get("business", {})
    result["business"] = {key: metric[key] for key in METRICS if key in metric}
    if include_classes and "per_class" in metric:
        result["business"]["per_class"] = [
            {key: row[key] for key in ("class_id", "class_name", "tp", "fp", "fn",
                                       "precision", "recall") if key in row}
            for row in metric["per_class"]]
    feedback = value.get("object_feedback", {})
    result["object_feedback"] = {key: feedback[key] for key in (*CHANGES, "parent", "file")
                                 if key in feedback}
    if "eligible_vs_w000" in value:
        result["eligible_vs_w000"] = value["eligible_vs_w000"]
    return result


def compact_batch(result):
    return {**result, "trials": [
        {**{key: val for key, val in row.items() if key not in ("upstream_proof", "evaluation")},
         **({"evaluation": compact_evaluation(row["evaluation"], include_classes=False)}
                  if "evaluation" in row else {})}
        for row in result.get("trials", [])]}


class TaskEvolution:
    def __init__(self, workspace, stage1, development, fast_names, profile, remaining_seconds):
        self.workspace = workspace
        self.root = workspace.root.parent / "task-evolution"
        self.root.mkdir(parents=True, exist_ok=True)
        self.profile = profile
        self.remaining_seconds = remaining_seconds
        self.development = list(development)
        self.names = {"screen": fixed_screen(development, fast_names), "full": self.development}
        self.baseline_cases = workspace._cases("W000")
        self.atlas = ensure(stage1, Path(stage1).parent / "error-atlas")
        self.full_baseline = counts(self.baseline_cases)
        if (self.atlas.summary["images"] != len(self.development)
                or any(self.full_baseline[k] != self.atlas.summary[k] for k in ("tp", "fp", "fn"))):
            raise ValueError("W000 atlas/evidence does not match the frozen development population")
        screen_names = set(self.names["screen"])
        self.baselines = {"full": self.full_baseline,
                          "screen": counts([x for x in self.baseline_cases
                                            if x["image"] in screen_names])}
        self.manifests = {}
        for scope, names in self.names.items():
            path = self.root / (scope + "-manifest.json")
            if path.exists():
                if read_json(path, max_bytes=4 * 1024**2) != names:
                    raise ValueError("Task evaluation manifest changed")
            else:
                atomic_json(path, names, create=True)
            self.manifests[scope] = path
        if not (self.root / "champion.json").exists():
            atomic_json(self.root / "champion.json", self.champion())

    def _result_paths(self, scope):
        return sorted((self.root / scope).glob("W*/result.json"))

    def results(self, scope):
        rows = []
        for path in self._result_paths(scope):
            row = read_json(path, max_bytes=8 * 1024**2)
            if (row["scope"] != scope or row["version"] != path.parent.name
                    or row["evaluation_set"]["manifest_sha256"] != sha256_file(self.manifests[scope])):
                raise ValueError("Task evaluation result binding changed")
            rows.append(row)
        return rows

    def champion(self):
        rows = [r for r in self.results("full") if r["eligible_vs_w000"]]
        if not rows:
            return {"version": "W000", "business": self.full_baseline,
                    "scope": "full", "eligible_vs_w000": False}
        return max(rows, key=lambda row: (row["business"]["recall"],
                                          row["business"]["precision"], row["version"]))

    @staticmethod
    def class_summary(atlas, class_id=None):
        rows = atlas.class_stats()
        if class_id is not None:
            return [row for row in rows if row["class_id"] == class_id]
        keys = ("class_id", "name", "threshold", "business_included", "gt", "tp", "fp",
                "fn", "precision", "recall", "fn_types", "fp_types", "e01_gap_buckets")
        return [{key: row[key] for key in keys if key in row} for row in rows]

    def initial(self):
        return {"summary": self.atlas.summary, "class_stats": self.class_summary(self.atlas),
                "scopes": {"fast": self.workspace.eval_manifest_images,
                           "screen": len(self.names["screen"]), "full": len(self.development)},
                "baseline_screen": self.baselines["screen"],
                "note": "All development rows are available for fitting. Use query_error_atlas. "
                        "Class 19 has no business threshold and is excluded from business metrics."}

    def query(self, arguments, *, call_id=None):
        version = arguments.get("version") or self.champion()["version"]
        if version == "W000":
            atlas = self.atlas
        else:
            row = next((r for r in self.results("full") if r["version"] == version), None)
            if row is None:
                raise APIError("atlas_unavailable", "Version needs a full development evaluation first")
            atlas = ErrorAtlas(row["atlas_directory"])
        try:
            action = arguments.get("action", "cases")
            filters = {key: arguments[key] for key in ("kind", "atlas_type", "class_id")
                       if key in arguments}
            limit = min(int(arguments.get("limit", 20)), 40)
            if action == "summary":
                value = {"summary": atlas.summary, "class_stats": self.class_summary(atlas, arguments.get("class_id"))}
            elif action == "groups":
                value = {"groups": atlas.groups(**filters, limit=limit)}
            elif action == "case":
                value = {"case": atlas.case(arguments["case_id"])}
            else:
                value = atlas.query(**filters, limit=limit, **{
                    key: arguments[key] for key in ("image", "tag", "max_gap", "min_gap",
                                                    "order", "offset") if key in arguments})
            return {"version": version, **value}
        finally:
            if atlas is not self.atlas:
                atlas.close()

    def _verify_saved(self, row, version, scope, record):
        if (row["version"] != version or row["scope"] != scope
                or row["state_sha256"] != record["state_sha256"]
                or row["evaluation_set"]["manifest_sha256"] != sha256_file(self.manifests[scope])
                or row["profile_sha256"] != business.json_sha256(self.profile)
                or sha256_file(row["raw_predictions_file"]) != row["raw_sha256"]
                or sha256_file(row["weights_file"]) != row["weights_sha256"]):
            raise ValueError("Stored task evaluation provenance changed")
        return row

    def evaluate(self, arguments, *, call_id=None):
        version = arguments["version"]
        scope = arguments.get("scope", "fast")
        if scope == "fast":
            return compact_evaluation(self.workspace.evaluate_candidate({"version": version}, call_id=call_id))
        if scope not in self.names or not re.fullmatch(r"W[0-9]{3,}", version):
            raise APIError("invalid_evaluation", "Use a real W version and fast/screen/full")
        if version == "W000":
            return {"version": version, "scope": scope, "business": self.baselines[scope],
                    "evaluation_set": {"images": len(self.names[scope]), "fixed": True,
                                       "manifest_sha256": sha256_file(self.manifests[scope])},
                    "note": "Frozen W000 cache, no new inference"}
        ws = self.workspace
        record = ws.adapter.registry().metadata(version)
        parent = record["parents"][0]["id"]
        target = self.root / scope / version
        target.mkdir(parents=True, exist_ok=True)
        saved = target / "result.json"
        if saved.is_file():
            return compact_evaluation(self._verify_saved(read_json(saved, max_bytes=8 * 1024**2),
                                                         version, scope, record))
        timeout = int(self.remaining_seconds() - 60)
        if timeout < 30:
            raise APIError("round_closing", "Not enough wall time to start a candidate evaluation")
        ws.budget.precharge({"evaluations": 1}, reason=f"task {scope} {version}")
        attempt = target / ("attempt-" + secrets.token_hex(6))
        attempt.mkdir()
        started = time.monotonic()
        names = self.names[scope]
        try:
            with ws.broker.evaluation(), ws.broker.gpu():
                state = ws._state(version)
                if ws.upstream_policy is not None:
                    ws.upstream_policy.validate(state, ws._state(parent))
                weights = ws.adapter.checkpoint_for(version, state, attempt)
                raw = attempt / "predictions_raw.jsonl"
                actual = ws.adapter.evaluate(weights, manifest=self.manifests[scope], limit=len(names),
                                             timeout=timeout, cache=False,
                                             save_raw_predictions=raw)
                if actual["images"] != names or actual["image_count"] != len(names):
                    raise ValueError("Candidate evaluator did not cover the exact manifest")
                if actual["weights_sha256"] != sha256_file(weights):
                    raise ValueError("Candidate evaluator weights hash mismatch")
                analysis = business.analyze_cache(raw, ws.adapter.labels_dir(), self.profile,
                                                  names=names, device=str(ws.adapter.device))
                metric = analysis["business"]
                candidate_cases = [{**x, "version": version} for x in analysis["cases"]
                                   if any(x["metric_contribution"].values())]
                allowed = set(names)
                before = [x for x in self.baseline_cases if x["image"] in allowed]
                paired = compare_cases(before, candidate_cases, parent="W000", version=version,
                                       device=str(ws.adapter.device))
                if (paired["repaired_fn"] - paired["broken_tp"] != metric["tp"] - self.baselines[scope]["tp"]
                        or paired["new_fp"] - paired["removed_fp"] != metric["fp"] - self.baselines[scope]["fp"]):
                    raise ValueError("Paired task changes do not reconcile with metrics")
            baseline = self.baselines[scope]
            case_path = attempt / "cases.jsonl"
            business.write_jsonl_new(case_path, candidate_cases)
            feedback_path = attempt / "changes.jsonl"
            business.write_jsonl_new(feedback_path, paired["rows"])
            result = {"version": version, "parent": parent, "scope": scope,
                      "seconds": time.monotonic() - started,
                      "state_sha256": record["state_sha256"], "weights_file": str(weights),
                      "weights_sha256": sha256_file(weights),
                      "profile_sha256": business.json_sha256(self.profile),
                      "raw_predictions_file": str(raw), "raw_sha256": sha256_file(raw),
                      "cases_file": str(case_path), "cases_sha256": sha256_file(case_path),
                      "evaluation_set": {"fixed": True, "images": len(names),
                                         "manifest_sha256": sha256_file(self.manifests[scope])},
                      "business": {**{k: metric[k] for k in METRICS}, "per_class": metric["per_class"]},
                      "business_delta": {k: metric[k] - baseline[k] for k in METRICS},
                      "eligible_vs_w000": eligible(metric, baseline),
                      "object_feedback": {k: paired[k] for k in CHANGES} | {
                          "parent": "W000", "file": str(feedback_path),
                          "sha256": sha256_file(feedback_path)}}
            if scope == "full":
                # Candidate evidence is generated only from the new real prediction cache.
                atomic_json(attempt / "profile.json", self.profile, create=True)
                atomic_json(attempt / "report.json", {"version": version,
                            "population": "development8381", "aggregate": metric}, create=True)
                atlas_dir = attempt / "atlas"
                build(attempt, atlas_dir)
                result["atlas_directory"] = str(atlas_dir)
                evidence = ws._evidence_dir(version)
                evidence.mkdir(parents=True, exist_ok=True)
                import shutil
                for source, name in ((case_path, "cases.jsonl"), (raw, "predictions_raw.jsonl")):
                    dest = evidence / name
                    if dest.exists():
                        if sha256_file(dest) != sha256_file(source):
                            raise ValueError("Candidate evidence already exists with different bytes")
                    else:
                        shutil.copy2(source, dest)
                atomic_json(evidence / "images.json", analysis["image_rows"])
                atomic_json(evidence / "images_manifest.json", names)
                atomic_json(evidence / "manifest.json", {"version": version,
                            "state_sha256": record["state_sha256"], "images": len(names),
                            "metric_scope": "business/user_thresholds@IoU.3",
                            "raw_predictions_file": str(evidence / "predictions_raw.jsonl")})
                ws._cases_cache.pop(version, None)
            atomic_json(saved, result, create=True)
            if scope == "full":
                atomic_json(self.root / "champion.json", self.champion())
            return compact_evaluation(result)
        except Exception as error:
            atomic_json(attempt / "failure.json", {"type": type(error).__name__,
                        "message": str(error)[:2000]})
            raise

    def status(self):
        ws = self.workspace
        events = [x["event"] for x in ws.journal.verify()]
        candidates = [x["observation"]["version"] for x in events if x["kind"] == "candidate"
                      and not x["observation"].get("noop")]
        fast = [compact_evaluation(x["observation"], include_classes=False) for x in events if x["kind"] == "evaluation"]
        screen = [compact_evaluation(r, include_classes=False) for r in self.results("screen")]
        full = [compact_evaluation(r, include_classes=False) for r in self.results("full")]
        last = max((i for i, event in enumerate(events)
                    if event["kind"] in ("candidate", "evaluation")), default=-1)
        idle = sum(event["kind"] in ("program", "forward_capture", "case_intervention")
                   for event in events[last + 1:])
        best = self.champion()
        value = {"candidates": len(set(candidates)), "fast_evaluations": len(fast),
                 "screen_evaluations": screen[-8:], "full_evaluations": full[-8:],
                 "full_evaluation_count": len(full),
                 "best_full": compact_evaluation(best), "last_fast_evaluations": fast[-6:],
                 "analysis_without_edit": idle,
                 "best_error_summary": (self.atlas.summary if best["version"] == "W000"
                                        else read_json(Path(best["atlas_directory"]) / "summary.json"))}
        if idle >= 5:
            value["next_action"] = ("No recent actual edit/evaluation. Submit a meaningful replacement "
                                    "archive and evaluate it, change the route, or report a concrete tool blocker.")
        return value

    def finalize(self):
        """Spend no extra Astra calls: if possible, full-evaluate one promising real candidate."""
        if self.champion()["version"] != "W000":
            return None
        done = {row["version"] for row in self.results("full")}
        screen = self.results("screen")
        rows = [row for row in screen if row["version"] not in done
                and row["business"]["f1"] > self.baselines["screen"]["f1"]]
        if not rows:
            fast_base = (self.workspace.eval_baseline or {}).get("business", {})
            if "f1" not in fast_base:
                return None
            rows = [entry["event"]["observation"] for entry in self.workspace.journal.verify()
                    if entry["event"]["kind"] == "evaluation"
                    and entry["event"]["observation"]["version"] not in done
                    and entry["event"]["observation"].get("business", {}).get("f1", 0) > fast_base["f1"]]
        if not rows or self.remaining_seconds() < 120:
            return None
        # Prefer Pareto improvements, then F1. Full evaluation, never a subset,
        # determines whether a new champion is accepted.
        selected = max(rows, key=lambda row: (
            (row.get("business_delta", {}).get("precision", -1) >= 0
             and row.get("business_delta", {}).get("recall", -1) > 0),
            row["business"]["f1"], row["business"]["recall"]))
        return self.evaluate({"version": selected["version"], "scope": "full"})

    def tool(self):
        return {"description": "Query full-development business errors for W000 or a fully evaluated candidate. "
                               "Find E01 near-threshold FN, FP, and TP controls by class and gap; no inference.",
                "schema": {"type": "object", "properties": {
                    "version": {"type": "string"},
                    "action": {"type": "string", "enum": ["summary", "groups", "cases", "case"]},
                    "kind": {"type": "string", "enum": ["fn", "fp", "tp"]},
                    "atlas_type": {"type": "string", "enum": ["E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08"]},
                    "class_id": {"type": "integer", "minimum": 0, "maximum": 19},
                    "case_id": {"type": "string"}, "image": {"type": "string"}, "tag": {"type": "string"},
                    "max_gap": {"type": "number"}, "min_gap": {"type": "number"},
                    "order": {"type": "string", "enum": ["gap", "confidence", "case_id"]},
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 40}},
                    "additionalProperties": False}, "handler": self.query}
