"""Evidence accounting for the existing lab, not a researcher or an algorithm.

Staging, reading, capturing, solving and validation are different facts. A
researcher's per-sample numerical declarations are checked against host inputs,
GT, captures, output hashes and source; they are not a proof of causal learning.
"""

import math
import re
from pathlib import Path

from kernel.common import decode_json, read_json, sha256_file
from .business import group_key

DEFAULT_REQUIREMENTS = {
    "solve_images": 64, "solve_groups": 32,
    "fn_images": 32, "tp_images": 32, "fp_images": 16,
    "backbone_layers": 3, "neck_layers": 3,
    "edited_layers": 4, "transfer_images": 8, "transfer_groups": 8,
}
PHASES = ("analysis", "solve", "selection", "transfer")
NOTE = (
    "Read/capture counts are host observations; analysis/solve/transfer counts "
    "are source-bound, per-case numerical declarations, not an unforgeable "
    "proof that every sample influenced the solution or that RSI improved."
)


def layer(name):
    match = re.match(r"(?:param:|buffer:)?model\.(\d+)(?:\.|$)", str(name))
    return int(match[1]) if match else None


def _jsonl(path, *, max_bytes=4 * 1024**2):
    if not path.is_file():
        return []
    if path.is_symlink() or path.stat().st_size > max_bytes:
        raise ValueError("Usage log must be a bounded regular file")
    return [decode_json(line) for line in path.read_bytes().splitlines() if line.strip()]


def _research_artifact_name(artifact):
    """Legacy SDK /out/<plainfile> declarations refer to collected basenames.

    Do not use Path.name/resolve to sanitize an arbitrary path: reject every
    other absolute, nested or traversal spelling before accessing an artifact.
    Keep this boundary in sync with the standalone SDK in sandbox._LAB_API.
    """
    if not isinstance(artifact, str):
        raise ValueError("Research artifact must be a plain filename or /out/<plainfile>")
    name = artifact[len("/out/"):] if artifact.startswith("/out/") else artifact
    if (not name or name in {".", ".."} or "/" in name
            or chr(92) in name or chr(0) in name):
        raise ValueError("Research artifact must be a plain filename or /out/<plainfile>")
    return name


def collect_usage(job_dir, *, binding, files, cases, modules, captures, programs):
    """Read-only validation against the supplied host provenance and manifest.

    Invalid/missing usage never makes a successful scientific job disappear.
    Legacy /out/<plainfile> artifacts normalize only in the returned samples;
    original logs and their collected hashes are never rewritten.
    """
    result = {"valid": False, "samples": [], "reads": [], "note": NOTE}
    try:
        out = Path(job_dir) / "out"
        output_hashes = {item["name"]: item["sha256"] for item in files}
        reads = _jsonl(out / "research_reads.jsonl")
        rows = _jsonl(out / "research_usage.jsonl")
        for name in ("research_reads.jsonl", "research_usage.jsonl"):
            if (out / name).exists() and sha256_file(out / name) != output_hashes.get(name):
                raise ValueError("Usage log is not in the collected output manifest")
        inputs = set(binding["inputs"])
        slots = {(item["capture_id"], row["name"]): row
                 for item in captures for row in item["files"]}
        read_images = set()
        read_slots = set()
        if any(not isinstance(row, dict) for row in reads):
            raise ValueError("Each read log entry must be an object")
        input_reads = {row.get("image") for row in reads if row.get("kind") == "input"}
        method_calls = []
        for read in reads:
            if read.get("kind") == "input" and read.get("image") in inputs:
                read_images.add(read["image"])
            elif read.get("kind") == "capture":
                key = (read.get("capture_id"), read.get("name"))
                if key not in slots:
                    raise ValueError("Usage references a capture not mounted in this job")
                read_images.add(slots[key]["image"])
                # [input] (optionally with a list index) is a trailing slot
                # marker, not permission to truncate arbitrary module names.
                module = re.sub(r"\[input\](?:\[(?:0|[1-9][0-9]*)\])?$", "",
                                slots[key]["module_slot"])
                read_slots.add((slots[key]["image"], module))
            elif (read.get("kind") == "module" and read.get("image") in input_reads
                  and read.get("image") in inputs and read.get("module") in modules):
                read_slots.add((read["image"], read["module"]))
            elif (read.get("kind") == "method" and isinstance(read.get("images"), list)
                  and isinstance(read.get("artifacts"), list)):
                method_calls.append(read)
            else:
                raise ValueError("Usage references an input not mounted in this job")
        result["reads"] = sorted(read_images)
        indexed = {case["case_id"]: case for case in cases}
        seen = set()
        checked_artifacts = set()
        checked_methods = {}
        for row in rows:
            if not isinstance(row, dict) or set(row) - {
                    "image", "case_id", "role", "phase", "modules", "artifact",
                    "measurements", "metadata", "method_id", "candidate_file"}:
                raise ValueError("Invalid per-sample usage fields")
            image, phase, role = row.get("image"), row.get("phase"), row.get("role")
            case = indexed.get(row.get("case_id"))
            if (phase not in PHASES or role not in {"fn", "tp", "fp"}
                    or case is None or case["image"] != image
                    or not case.get("metric_contribution", {}).get(role)
                    or image not in read_images):
                raise ValueError("Sample role/identity is not backed by GT and an actual read")
            selected = row.get("modules")
            if (not isinstance(selected, list) or not selected
                    or any(name not in modules for name in selected)):
                raise ValueError("Use exact named modules that exist in the real model")
            missing_reads = [name for name in selected if (image, name) not in read_slots]
            if missing_reads:
                raise ValueError("Analysis modules need an actual CPU forward hook or read GPU capture: "
                                 + ", ".join(missing_reads))
            artifact = _research_artifact_name(row.get("artifact"))
            if (artifact.startswith("research_") or artifact not in output_hashes
                    or (out / artifact).is_symlink()):
                raise ValueError("Each sample needs a collected numerical-result artifact")
            if artifact not in checked_artifacts:
                if sha256_file(out / artifact) != output_hashes[artifact]:
                    raise ValueError("Numerical-result artifact changed")
                checked_artifacts.add(artifact)
            values = row.get("measurements")
            if "metadata" in row and not isinstance(row["metadata"], dict):
                raise ValueError("Research metadata must be a JSON object, not numerical evidence")
            if (not isinstance(values, dict) or not values or len(values) > 32
                    or any(type(value) not in (int, float) or not math.isfinite(value)
                           for value in values.values())):
                raise ValueError("Each sample needs finite numerical measurements")
            method_id = row.get("method_id")
            if phase == "transfer":
                program = next((item for item in programs if item["id"] == method_id), None)
                if program is None or not program.get("source_available"):
                    raise ValueError("Transfer must mount a registered, complete executable method")
                if method_id not in checked_methods:
                    paths = {item["name"]: item for item in program["files"]}
                    if "method.json" not in paths:
                        raise ValueError("Transfer method needs method.json, not only a fixed weight archive")
                    metadata_path = Path(program["root"]) / "method.json"
                    if sha256_file(metadata_path) != paths["method.json"]["sha256"]:
                        raise ValueError("Frozen method metadata changed")
                    method = read_json(metadata_path)
                    if not isinstance(method, dict):
                        raise ValueError("method.json must be an object")
                    source = method.get("source_file")
                    if (source not in paths or not str(source).endswith(".py")
                            or not method.get("conditions") or not method.get("failure_reasons")
                            or not method.get("improvement_over_parent") or not method.get("predicts")):
                        raise ValueError("Method needs source, conditions, failure reasons, change from old method and predictions")
                    checked_methods[method_id] = method
                source_file = checked_methods[method_id]["source_file"]
                source_hash = next(item["sha256"] for item in program["files"]
                                   if item["name"] == source_file)
                candidate_file = row.get("candidate_file")
                candidate_hash = output_hashes.get(candidate_file)
                if (not isinstance(candidate_file, str) or not candidate_file.endswith(".npz")
                        or candidate_file != Path(candidate_file).name or not candidate_hash):
                    raise ValueError("Transfer must name its newly generated replacement archive")
                if candidate_file not in checked_artifacts:
                    if sha256_file(out / candidate_file) != candidate_hash:
                        raise ValueError("Transfer replacement archive changed")
                    checked_artifacts.add(candidate_file)
                expected = {"name": candidate_file, "sha256": candidate_hash}
                if not any(call.get("method_id") == method_id and image in call.get("images", [])
                           and call.get("source_sha256") == source_hash
                           and expected in call.get("artifacts", []) for call in method_calls):
                    raise ValueError("Mounting a source is not executing it: use run_data_method on this batch")
            identity = (image, row["case_id"], phase, tuple(selected), method_id,
                        row.get("candidate_file"), candidate_hash if phase == "transfer" else None)
            if identity in seen:
                continue
            seen.add(identity)
            result["samples"].append({
                **row, "artifact": artifact, "gt_index": case.get("gt_index"),
                "group": group_key(image), "artifact_sha256": output_hashes[artifact],
                **({"candidate_sha256": candidate_hash} if phase == "transfer" else {}),
            })
        result["valid"] = bool(rows)
        if not rows:
            result["error"] = "No per-sample research_usage.jsonl; staged inputs are not solving evidence"
    except (ValueError, KeyError, TypeError, OSError) as error:
        result.update(valid=False, samples=[], error=str(error)[:500])
    return result


def recollect_usage(job_dir, *, binding, files, cases, modules, captures, programs):
    """Return a separate deterministic recovery view, never replay or persist.

    The caller must supply the original collected manifest and trusted
    cases/module catalogue/capture/program provenance, just as for collection.
    Do not regenerate hashes from current outputs or infer observed module
    reads from declared modules. Missing read evidence remains unresolved.
    This view does not update historical sources, outputs, status or journal,
    register programs, or award historical coverage in the current round.
    """
    usage = collect_usage(
        job_dir, binding=binding, files=files, cases=cases, modules=modules,
        captures=captures, programs=programs)
    return {
        "read_only": True,
        "research_usage": usage,
        "unresolved_issues": [] if usage["valid"] else [usage["error"]],
        "note": "Recovery view only; historical records and current-round coverage are unchanged.",
    }


def coverage(events, requirements=None):
    """Round-local accounting; historical candidate coverage cannot satisfy it."""
    requirements = dict(requirements or {})
    queried, staged, reads, captured, evaluated = set(), set(), set(), set(), set()
    samples = {phase: [] for phase in PHASES}
    analyzed_layers, edited_layers = set(), set()
    candidate_jobs, gpu_images, invalid_jobs = {}, {}, []
    for event in events:
        kind, value = event.get("kind"), event.get("observation", {})
        if kind == "sample_query":
            queried.update(value.get("images", []))
        elif kind == "forward_capture" and value.get("capture_artifacts"):
            captured.update(row["image"] for row in value["images"])
            job_id = candidate_jobs.get(value.get("version"))
            artifact = value["capture_artifacts"]
            feedback = value.get("object_feedback") or {}
            if (job_id and str(value.get("device", "")).startswith("cuda")
                    and not artifact.get("interventions")
                    and artifact.get("state_sha256") == job_id[3]
                    and feedback.get("state_sha256") == job_id[3] and feedback.get("sha256")):
                gpu_images.setdefault(job_id, set()).update(row["image"] for row in value["images"])
        elif kind == "program":
            staged.update(value.get("inputs", []))
            usage = value.get("research_usage", {})
            reads.update(usage.get("reads", []))
            if not usage.get("valid"):
                invalid_jobs.append(value.get("job_id"))
            elif value.get("exit_code") == 0 and not value.get("timed_out"):
                for row in usage["samples"]:
                    samples[row["phase"]].append({**row, "job_id": value["job_id"]})
                    if row["phase"] in {"analysis", "solve"}:
                        analyzed_layers.update(layer(name) for name in row["modules"])
        elif kind == "candidate" and value.get("job_id"):
            candidate_jobs[value["version"]] = (
                value["job_id"], value.get("replacement_file"), value.get("replacement_sha256"),
                value.get("state_sha256"))
        elif kind == "evaluation":
            proof = value.get("upstream_proof") or {}
            if proof and not proof.get("noop"):
                edited_layers.update(layer(key) for key in proof.get("changed_keys", [])
                                     if key.startswith("param:"))
            evaluated.update(value.get("evaluation_images", []))
            if value.get("job_id") and str(value.get("device", "")).startswith("cuda"):
                candidate = candidate_jobs.get(value["version"])
                if candidate and value.get("state_sha256") == candidate[3]:
                    gpu_images.setdefault(candidate, set()).update(value.get("evaluation_images", []))
    analyzed_layers.discard(None)
    edited_layers.discard(None)
    # Images/groups involved in direction fitting or method selection are not
    # new transfer problems, even if a different frame of that group is used.
    fitted_groups = {row["group"] for phase in ("analysis", "solve", "selection")
                     for row in samples[phase]}
    fitted_groups.update(group_key(name) for name in evaluated)
    transfer = [row for row in samples["transfer"] if row["group"] not in fitted_groups
                and not row.get("historical_fit_overlap", False)]
    stats = {}
    for phase, rows in samples.items():
        counted = transfer if phase == "transfer" else rows
        stats[phase] = {
            "images": len({row["image"] for row in counted}),
            "groups": len({row["group"] for row in counted}),
            "gt": len({(row["image"], row["gt_index"]) for row in counted
                       if row["gt_index"] is not None}),
            "cases": len({row["case_id"] for row in counted}),
        }
    solve = samples["solve"]
    counts = {
        "solve_images": stats["solve"]["images"], "solve_groups": stats["solve"]["groups"],
        **{role + "_images": len({row["image"] for row in solve if row["role"] == role})
           for role in ("fn", "tp", "fp")},
        "backbone_layers": sum(index <= 10 for index in analyzed_layers),
        "neck_layers": sum(11 <= index <= 22 for index in analyzed_layers),
        "edited_layers": len(edited_layers),
        "transfer_images": stats["transfer"]["images"],
        "transfer_groups": stats["transfer"]["groups"],
    }
    missing = {key: {"observed": counts[key], "required": minimum}
               for key, minimum in requirements.items() if counts[key] < minimum}
    gpu_transfer = [row for row in transfer
                    if any(key[:3] == (row["job_id"], row.get("candidate_file"),
                                       row.get("candidate_sha256")) and row["image"] in images
                           for key, images in gpu_images.items())]
    transfer_evaluations = len({row["job_id"] for row in gpu_transfer})
    gpu_transfer_images = len({row["image"] for row in gpu_transfer})
    if gpu_transfer_images < requirements.get("transfer_images", 0):
        missing["transfer_gpu_images"] = {
            "observed": gpu_transfer_images, "required": requirements["transfer_images"]}
    return {
        "queried_images": len(queried), "staged_images": len(staged),
        "read_images": len(reads), "captured_images": len(captured),
        "candidate_evaluation_images": len(evaluated), "phases": stats,
        "counts": counts, "analyzed_layers": sorted(analyzed_layers),
        "edited_layers": sorted(edited_layers),
        "transfer_gpu_evaluations": transfer_evaluations,
        "transfer_gpu_images": gpu_transfer_images,
        "invalid_or_unreported_jobs": invalid_jobs,
        "requirements": requirements, "missing": missing, "complete": False,
        "coverage_requirements_satisfied": not missing,
        "research_validated": False,
        "statistical_boundary": {
            "coverage": "Host evidence accounting only; not scientific completion",
            "research_validation": "unproven",
            "edited_layers": "Distinct parameter-edited model blocks, including open Head",
            "analyzed_regions": "Backbone 0-10, Neck 11-22; Head excluded from those minima",
        },
        "note": NOTE,
    }


def requirements_for(args):
    if getattr(args, "focused_round", False):
        return {}
    if not (getattr(args, "require_broad_research", False)
            or getattr(args, "research_set_setup", None)):
        return {}
    result = dict(DEFAULT_REQUIREMENTS)
    override = getattr(args, "research_requirements", None)
    if override is not None:
        if (not isinstance(override, dict) or set(override) - set(result)
                or any(type(value) is not int or value < 1 for value in override.values())):
            raise ValueError("Research requirements must be known positive integer minima")
        result.update(override)
    return result


def historical_fit_groups(root, current_root):
    """Conservative old fitting/capture/selection exposure, without replaying it."""
    from .business import iter_records
    result = set()
    for prior in Path(root).iterdir():
        jobs = prior / "workspace/sandbox/jobs"
        if prior == current_root:
            continue
        if jobs.is_dir():
            for job in jobs.glob("*/job.json"):
                result.update(group_key(name) for name in read_json(job).get("inputs", []))
        journal = prior / "workspace/journal.jsonl"
        if not journal.is_file():
            continue
        for row in _jsonl(journal, max_bytes=64 * 1024**2):
            event = row["event"]
            value = event.get("observation", {})
            if event.get("kind") in {"forward_capture", "image_view"}:
                result.update(group_key(item["image"]) for item in value.get("images", []))
                if value.get("image"):
                    result.add(group_key(value["image"]))
            elif event.get("kind") == "program":
                result.update(item["group"] for item in value.get("research_usage", {}).get("samples", []))
            elif event.get("kind") == "evaluation":
                result.update(group_key(name) for name in value.get("evaluation_images", []))
                raw = value.get("raw_predictions_file")
                if not value.get("evaluation_images") and raw and Path(raw).is_file():
                    result.update(group_key(record["image"]) for record in iter_records(raw))
    return result


def transfer_capacity(names, selection_names, prior_groups, requirements):
    excluded = set(prior_groups) | {group_key(name) for name in selection_names}
    eligible = [name for name in names if group_key(name) not in excluded]
    groups = {group_key(name) for name in eligible}
    enough = (len(eligible) >= requirements["transfer_images"]
              and len(groups) >= requirements["transfer_groups"])
    return {
        "eligible_images": len(eligible), "eligible_groups": len(groups),
        "required_images": requirements["transfer_images"],
        "required_groups": requirements["transfer_groups"],
        "eligible_names": eligible, "sufficient": enough,
        "note": "Do not lower minima, expose Validation, or spend Astra calls on an impossible frozen pool.",
    }


def continuation_feedback(progress, *, decisions, max_decisions):
    missing = progress["missing"]
    return (
        "研究尚未闭环。宿主核验的缺项：" + str(missing) +
        f"。已用决策{decisions}/{max_decisions}。"
        "请扩大真实错误/正确对照/误检的数学参与，探索尚未研究的Backbone/Neck层，"
        "从失败修订可执行方法并在未参与拟合或选模的新图像组重求解和GPU评价。"
        "只读取/捕获、增加候选、重复model.4/model.16或文字结论不能替代学习。"
        "按需分批归约，算法与具体层由你自主决定；失败允许，不要求伪造提升。"
        "预算到限仍停止并报告未完成项，不延长授权。"
    )
