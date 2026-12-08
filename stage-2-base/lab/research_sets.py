"""Create-only dev8381 Research/Validation freeze; no model or Astra calls.

Run this file directly with the existing yolo1 Python (and -B). Only metadata
under the known Stage-2 roots is inspected; tensor/checkpoint files are never
opened. Validation selection is filename/group based, never error based.
"""

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re

if __package__:
    from . import business
else:
    spec = importlib.util.spec_from_file_location(
        "_research_sets_business", Path(__file__).with_name("business.py"))
    business = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(business)

group_key = business.group_key  # Exact reuse, not a second implementation.
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SETUP = ROOT.parent / "stage-1/business-traffic-w000-gpubound/setup.json"
DEFAULT_OUTPUT = ROOT / "splits/traffic-research-1024-v1"
SEED = "traffic-research-1024-v1"
W000_STATE_SHA256 = "5d332956418d59a3533002e1480135b3cc50b46b989c01a87d43684feafb5b68"
W000_WEIGHTS_SHA256 = "7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2"
IMAGE_TOKEN = re.compile(r"(?<![\w.-])([\w.-]+\.(?:jpg|jpeg|png|bmp|webp))", re.I)
NOTE = (
    "Development Validation, not a fresh blind holdout: dev8381/all13356 and "
    "the original holdout have prior broad evaluation; development per-case "
    "metadata was historically available. Broad evaluation/availability alone "
    "is not treated as whole-pool fitting exclusion. Validation groups exclude "
    "recorded fitting, model-selection, task pixels, image views, captures and "
    "actual program inputs across traffic/pilot/RSI/DM history. Unknown exposure "
    "or inadequate capacity blocks freezing; exclusions are never relaxed."
)
PRUNED = {
    "chroot", "rootfs", "out", "work", "inputs", "data_programs", "kernel",
    "__pycache__", "registry", "exports", "eval-cache", "Ultralytics",
    "state-cache", "raw-cache", "annotated", "crops", "programs",
}


def stable(value, seed=SEED):
    return hashlib.sha256((seed + "\0" + str(value)).encode()).hexdigest()


def image_tokens(value):
    """Extract filenames from selected metadata fields, including case IDs."""
    if isinstance(value, str):
        return set(IMAGE_TOKEN.findall(value))
    if isinstance(value, dict):
        result = set()
        for key, item in value.items():
            result.update(image_tokens(key))
            result.update(image_tokens(item))
        return result
    if isinstance(value, (list, tuple)):
        return set().union(*(image_tokens(item) for item in value)) if value else set()
    return set()


class Inputs:
    """Read immutable snapshots and check again before publishing the freeze."""

    def __init__(self):
        self.hashes = {}

    def track(self, path, expected=None):
        path = Path(path).resolve(strict=True)
        digest = business.sha256_file(path)
        if expected is not None and digest != expected:
            raise ValueError("Input hash mismatch: " + str(path))
        if str(path) in self.hashes and self.hashes[str(path)] != digest:
            raise ValueError("Input changed while selecting: " + str(path))
        self.hashes[str(path)] = digest
        return path

    def read(self, path, expected=None):
        return business.read_json(self.track(path, expected))

    def lines(self, path):
        path = self.track(path)
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield business.decode_json(line)

    def verify(self):
        for path, digest in self.hashes.items():
            if business.sha256_file(path) != digest:
                raise ValueError("Input changed before publication: " + path)


def metadata_paths(root):
    """Bounded traversal of known metadata, never sandbox rootfs or tensors."""
    if not root.is_dir():
        return
    def failed(error):
        raise error
    for directory, children, files in os.walk(root, followlinks=False, onerror=failed):
        children[:] = sorted(child for child in children if child not in PRUNED)
        path = Path(directory)
        for filename in sorted(files):
            item = path / filename
            if filename in {"task.json", "job.json", "journal.jsonl"}:
                yield item
            elif filename == "manifest.json" and (
                    path.name == "research" or "captures" in path.parts):
                yield item
            elif filename == "record.json" and "registered" in path.parts:
                yield item
            elif filename == "index.jsonl" and path.name == "captures":
                yield item
            elif (filename == "images.json" or filename == "images_manifest.json") and (
                    "evidence" in path.parts or path.name == "research_pool_evidence"):
                yield item


def collect_exposures(root, setup_path, setup, names, inputs):
    """Union actual exposures, retaining reason/source and broad-eval notes."""
    root = Path(root).resolve()
    development = set(names)
    sources, missing, checked = [], [], set()

    def add(path, reason, value):
        tokens = sorted(image_tokens(value))
        sources.append({
            "source": str(Path(path).resolve()), "reason": reason,
            "sha256": inputs.hashes[str(Path(path).resolve())],
            "images": tokens, "development_images": sorted(set(tokens) & development),
            "groups": sorted({group_key(name) for name in tokens}),
        })

    def manifest(path, reason):
        value = inputs.read(path)
        business.safe_names(value, allow_empty=True)
        add(path, reason, value)

    # Explicit current fitting and model-selection manifests, not dev8381.
    for key, reason in (("research_manifest", "stage1_fitting_manifest"),
                        ("eval_manifest", "stage1_fixed128_model_selection")):
        path = resolve_setup_path(setup_path, setup[key])
        manifest(path, reason)

    # Both current and old pilot assets; include the old authorized fitting pool.
    for directory in (root / "pilot-01", root / "stage-2-base/pilot-01"):
        if not directory.exists():
            continue
        for pattern in ("eval*.json", "fixed*.json", "fitting*.json",
                        "research*images.json", "research_selection.json"):
            for path in sorted(directory.glob(pattern)):
                if path in checked:
                    continue
                checked.add(path)
                value = inputs.read(path)
                add(path, "historic_pilot_fit_or_fixed_selection", value)

    # Setup/selection records may carry earlier cohorts or manifest references.
    records = [root / part / "setup.json" for part in ("pilot-01", "rsi-v1", "rsi-cap")]
    for part in ("rsi-v1", "dm-rsi"):
        records.extend(sorted((root / part).glob("selection*.json")))
        records.extend(sorted((root / part / "selections").glob("*/*.json")))
        records.extend(sorted((root / part).glob("run*.json")))
    for path in records:
        if not path.is_file():
            continue
        value = inputs.read(path)
        # Only named fitting fields. Do not recurse through broad-eval reports.
        def fields(item):
            if not isinstance(item, dict):
                return
            for key, entry in item.items():
                if key in {"research_images", "research_pixel_pool", "fitting_images",
                           "eval_images", "cohorts", "selected_cases"}:
                    add(path, "historic_setup_fit_or_selection:" + key, entry)
                elif key == "eval_manifest" and isinstance(entry, str):
                    target = resolve_history_path(root, path, entry)
                    if target is None:
                        missing.append("Unresolved eval manifest: " + str(path) + ": " + entry)
                    else:
                        values = inputs.read(target)
                        business.safe_names(values)
                        if len(values) in {8381, 13356, 2725}:
                            # Already evaluated development, not fresh/blind.
                            continue
                        add(target, "historic_fixed_model_selection", values)
                elif isinstance(entry, dict):
                    fields(entry)
        fields(value)

    known_roots = [root / "traffic-research", root / ".runtime/model",
                   root / "rsi-cap/runs"]
    inventory = set()
    for known in known_roots:
        for path in metadata_paths(known):
            inventory.add(path.resolve())
    for path in sorted(inventory):
        if path.name.endswith(".jsonl"):
            for index, row in enumerate(inputs.lines(path), 1):
                event = row.get("event", row)
                kind = event.get("kind")
                if path.name == "index.jsonl" or kind in {
                        "forward_capture", "image_view", "trace_case",
                        "case_intervention", "intervention"}:
                    add(path, "historic_capture_or_view:" + str(index), event)
                elif kind == "program":
                    job = event.get("observation", {}).get("job_id")
                    job_path = path.parent / "sandbox/jobs" / str(job)
                    if not ((job_path / "job.json").is_file()
                            or (job_path / "research/manifest.json").is_file()):
                        missing.append("Missing program input binding: " + str(job_path))
            continue
        value = inputs.read(path)
        if path.name == "task.json":
            def task_fields(item):
                if isinstance(item, dict):
                    return {key: task_fields(entry) for key, entry in item.items()
                            if key not in {"development_manifest", "development", "image_rows"}}
                return item
            add(path, "historic_traffic_task_filenames", task_fields(value))
        elif path.name == "job.json" or path.parent.name == "research":
            if "inputs" not in value:
                missing.append("Missing inputs in job metadata: " + str(path))
            else:
                add(path, "historic_actual_program_inputs", value["inputs"])
        elif path.name in {"record.json", "manifest.json"}:
            add(path, "historic_capture_source", value)
        else:
            # Only small actual fitting evidence. All-dev evidence is available,
            # but its copied images_manifest is NOT proof that a program used it.
            tokens = image_tokens(value)
            if len(tokens) not in {8381, 13356, 2725}:
                add(path, "historic_bounded_fitting_evidence", value)
    exposed = set().union(*(set(row["groups"]) for row in sources)) if sources else set()
    excluded = sorted(name for name in names if group_key(name) in exposed)
    return {
        "sources": sources, "unresolved": sorted(set(missing)),
        "excluded_groups": sorted(exposed), "excluded_development_images": excluded,
        "direct_development_images": sorted(set().union(
            *(set(row["development_images"]) for row in sources))) if sources else [],
        "metadata_inventory": [str(path) for path in sorted(inventory)],
        "known_roots": [str(path) for path in known_roots],
        "policy": NOTE,
        "not_exclusion_sets": ["proposal.development", "copied all-development evidence",
                               "dev8381/all13356/old-holdout broad evaluation alone"],
    }


def resolve_setup_path(setup_path, value):
    path = Path(value)
    path = path if path.is_absolute() else Path(setup_path).parent / path
    path = path.resolve(strict=True)
    if not path.is_relative_to(ROOT.parent):
        raise ValueError("Stage1 input is outside the project: " + str(path))
    return path


def resolve_history_path(root, source, value):
    path = Path(value)
    candidates = [path] if path.is_absolute() else [
        root / path, source.parent / path, root.parent / path]
    return next((item.resolve() for item in candidates
                 if item.is_file() and item.resolve().is_relative_to(root.parent)), None)


def feasibility(names, excluded_groups, research_count=1024, validation_count=1024):
    groups = defaultdict(list)
    for name in business.safe_names(names):
        groups[group_key(name)].append(name)
    clean = {key: values for key, values in groups.items() if key not in excluded_groups}
    return {
        "source_images": len(names), "source_groups": len(groups),
        "excluded_images": sum(len(v) for k, v in groups.items() if k in excluded_groups),
        "excluded_groups_in_source": len(set(groups) & set(excluded_groups)),
        "clean_images": sum(map(len, clean.values())), "clean_groups": len(clean),
        "requested_research": research_count, "requested_validation": validation_count,
        "group_sizes": {key: len(value) for key, value in sorted(groups.items())},
        "feasible": (len(names) >= research_count + validation_count
                     and sum(map(len, clean.values())) >= validation_count
                     and len(groups) >= 2),
    }


def diagnose(stage1_setup=DEFAULT_SETUP):
    """Read-only capacity diagnosis; no artifact publication or GPU access."""
    inputs = Inputs()
    setup_path = Path(stage1_setup).resolve()
    setup = inputs.read(setup_path)
    if setup.get("status") != "complete" or setup.get("version") != "W000":
        raise ValueError("Require completed original W000 Stage1 setup")
    names, _ = business.bind_development_manifest(
        ROOT / "splits/proposal.json",
        resolve_setup_path(setup_path, setup["development_manifest"]))
    exposures = collect_exposures(ROOT, setup_path, setup, names, inputs)
    result = feasibility(names, set(exposures["excluded_groups"]))
    result["unresolved"] = exposures["unresolved"]
    result["exposure_sources"] = len(exposures["sources"])
    result["metadata_files"] = len(exposures["metadata_inventory"])
    result["direct_development_images"] = len(exposures["direct_development_images"])
    result["feasible"] = result["feasible"] and not result["unresolved"]
    inputs.verify()
    return result


class SelectionBlocked(ValueError):
    pass


def validation_sample(names, excluded_groups, count=1024, research_count=1024, seed=SEED):
    """Reserve whole clean groups; pick frames without using cases/predictions.

    Exact counts mean unselected frames in reserved groups remain unused. A
    capacity-aware DP prevents a large reserved group from starving Research.
    The first feasible hash-ordered group subset is chosen, not the best errors.
    """
    groups = defaultdict(list)
    for name in business.safe_names(names):
        if group_key(name) not in excluded_groups:
            groups[group_key(name)].append(name)
    upper = len(names) - research_count
    reachable = {0: ()}
    chosen = None
    for key in sorted(groups, key=lambda k: (stable(k, seed + "-validation"), k)):
        size = len(groups[key])
        for total, subset in sorted(list(reachable.items()), reverse=True):
            new = total + size
            if new <= upper and new not in reachable:
                reachable[new] = subset + (key,)
        viable = [total for total in reachable if count <= total <= upper]
        if viable:
            chosen = reachable[min(viable)]
            break
    if chosen is None:
        raise SelectionBlocked("No group-isolated allocation can meet both exact counts")
    queues = [deque(sorted(groups[key], key=lambda n: (stable(n, seed + "-validation"), n)))
              for key in chosen]
    selected = []
    while len(selected) < count:
        for queue in queues:
            if queue and len(selected) < count:
                selected.append(queue.popleft())
    return selected, set(chosen)


def class_weight(cls):
    return 0.25 if cls in {0, 1, 17, 18, 19} else 2.0 if cls in {10, 16} else 1.0


def case_stratum(case):
    kind = case["error_type"]
    cls = case.get("gt_class") if case.get("gt_class") is not None else case.get("pred_class")
    cls = -1 if cls is None else int(cls)
    candidate = case.get("counterfactual_low_candidate") or {}
    confidence = candidate.get("confidence", case.get("confidence"))
    score_bin = -1 if confidence is None else min(4, int(float(confidence) * 5))
    box = case.get("gt_box") or case.get("pred_box") or [0, 0, 0, 0]
    area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
    importance = 3.0 if kind in {"low_confidence_fn", "class_confusion_fp"} else 1.0
    weight = class_weight(cls) * importance
    # Rank low FN candidates closest to their frozen threshold first.
    threshold = case.get("gt_threshold", case.get("threshold")) or 1.0
    score = weight + (float(confidence) / threshold if confidence is not None else 0.0)
    return (cls, kind, size, score_bin), weight, score


def research_sample(names, cases, count=1024, seed=SEED):
    """Weighted scored round robin over class/error/size/score and groups."""
    business.safe_names(names)
    allowed = set(names)
    strata, weights, with_cases = defaultdict(lambda: defaultdict(dict)), {}, set()
    for case in cases:
        name = case["image"]
        if name not in allowed:
            continue
        with_cases.add(name)
        key, weight, score = case_stratum(case)
        weights[key] = weight
        group = strata[key][group_key(name)]
        group[name] = max(score, group.get(name, float("-inf")))
    for name in allowed - with_cases:
        key = (-1, "background_clean", "small", -1)
        strata[key][group_key(name)][name] = 1.0
        weights[key] = 1.0
    queues = {
        key: {group: deque(sorted(rows, key=lambda n: (-rows[n], stable(n, seed), n)))
              for group, rows in groups.items()}
        for key, groups in strata.items()
    }
    served, group_served, selected, seen, reasons = Counter(), Counter(), [], set(), []
    while queues and len(selected) < count:
        key = min(queues, key=lambda k: (served[k] / weights[k], -weights[k], k))
        groups = queues[key]
        for group in list(groups):
            while groups[group] and groups[group][0] in seen:
                groups[group].popleft()
            if not groups[group]:
                del groups[group]
        if not groups:
            del queues[key]
            continue
        group = min(groups, key=lambda g: (group_served[g], stable(g, seed), g))
        name = groups[group].popleft()
        selected.append(name)
        seen.add(name)
        served[key] += 1
        group_served[group] += 1
        reasons.append({"image": name, "group": group, "class_id": key[0],
                        "error_type": key[1], "size_bin": key[2], "score_bin": key[3],
                        "ranking_weight": weights[key]})
    if len(selected) != count:
        raise SelectionBlocked("Research has fewer candidates than the exact requested count")
    return selected, reasons


def fast_sample(research, count=128, seed=SEED):
    """Filename-only deterministic group sampling, ONLY inside Research."""
    groups = defaultdict(list)
    for name in business.safe_names(research):
        groups[group_key(name)].append(name)
    if len(research) < count:
        raise SelectionBlocked("Research cannot provide fast128")
    queues = [deque(sorted(groups[key], key=lambda n: (stable(n, seed + "-fast"), n)))
              for key in sorted(groups, key=lambda g: (stable(g, seed + "-fast"), g))]
    result = []
    while len(result) < count:
        for queue in queues:
            if queue and len(result) < count:
                result.append(queue.popleft())
    return result


def summary(names, audit_rows, cases):
    wanted = set(names)
    perclass = [0] * 20
    perclass_images = [0] * 20
    for name in names:
        for cls, value in enumerate(audit_rows[name]["instances_per_class"]):
            perclass[cls] += value
            perclass_images[cls] += int(value > 0)
    errors, by_class, strata = Counter(), defaultdict(Counter), Counter()
    for case in cases:
        if case["image"] in wanted:
            errors[case["error_type"]] += 1
            key, _, _ = case_stratum(case)
            by_class[str(key[0])][key[1]] += 1
            strata["/".join(map(str, key))] += 1
    return {
        "images": len(names), "groups": len({group_key(name) for name in names}),
        "images_per_group": dict(sorted(Counter(map(group_key, names)).items())),
        "instances_per_class": perclass, "images_per_class": perclass_images,
        "errors": dict(sorted(errors.items())),
        "errors_per_class": {key: dict(value) for key, value in sorted(by_class.items())},
        "class_error_size_score_counts": dict(sorted(strata.items())),
        "metrics_weighted": False, "class19_business_included": False,
    }


def _write(path, value, jsonl=False):
    # Exclusive create. No replacement, cleanup, deletion, or implicit resume.
    with Path(path).open("x", encoding="utf-8") as stream:
        if jsonl:
            for row in value:
                stream.write(business.canonical_json(row).decode() + "\n")
        else:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    Path(path).chmod(0o600)


def freeze(stage1_setup=DEFAULT_SETUP, output=DEFAULT_OUTPUT, device="cuda:0", seed=SEED,
           resume_blocked=False):
    """Return the manifest, or publish only failure diagnostics and raise."""
    setup_path, output = Path(stage1_setup).resolve(), Path(output).resolve()
    if not output.is_relative_to(ROOT / "splits") or output == ROOT / "splits":
        raise ValueError("Output must be a new directory inside Stage-2 splits")
    resuming = output.exists()
    if resuming:
        permitted = {"feasibility.json", "input_hashes.json", "exclusions.json"}
        if (not resume_blocked or not output.is_dir()
                or not {item.name for item in output.iterdir()} <= permitted
                or not (output / "feasibility.json").is_file()
                or business.read_json(output / "feasibility.json").get("status") != "blocked"):
            raise FileExistsError("Frozen output already exists; no overwrite or deletion: " + str(output))
    if not output.parent.is_dir():
        raise ValueError("Output parent must already exist")
    inputs = Inputs()
    report = {"schema_version": 1, "status": "blocked", "comparability_note": NOTE}
    exclusions = None
    try:
        setup = inputs.read(setup_path)
        if setup.get("status") != "complete" or setup.get("version") != "W000":
            raise ValueError("Require completed original W000 Stage1 setup")
        files = {str(Path(path).resolve()): digest for path, digest in setup["files"].items()}
        def path(key):
            value = resolve_setup_path(setup_path, setup[key])
            if str(value) not in files:
                raise ValueError("Stage1 input lacks completed artifact hash: " + key)
            inputs.track(value, files[str(value)])
            return value
        proposal = ROOT / "splits/proposal.json"
        inputs.track(proposal, setup["identity"]["proposal_file_sha256"])
        names, binding = business.bind_development_manifest(proposal, path("development_manifest"))
        profile_path = path("profile")
        profile = business.load_profile(profile_path)
        cases_path, rows_path, raw_path = path("cases"), path("image_rows"), path("raw_predictions")
        # Audited root metadata, not a new image/pixel audit.
        audit_path = setup_path.parent / "audit.json"
        if str(audit_path) not in files:
            raise ValueError("Stage1 audit lacks completed artifact hash")
        audit = inputs.read(audit_path, files[str(audit_path)])
        if audit["data_sha256"] != setup["identity"]["data_sha256"]:
            raise ValueError("Saved Stage1 audit data identity mismatch")
        audit_rows = {row["image"]: row for row in audit["rows"]}
        if set(audit_rows) != set(names) or len(audit["rows"]) != len(names):
            raise ValueError("Saved audit does not exactly cover development")
        metadata = inputs.read(path("raw_cache_metadata"))
        # Exact Stage1 verify_merged_cache convention: output is not part of
        # the cache identity. Do not weaken any runtime/checkpoint/data fields.
        cache_identity = {key: value for key, value in setup["identity"].items() if key != "output"}
        checkpoint = metadata.get("checkpoint", {})
        if (checkpoint.get("state_sha256") != W000_STATE_SHA256
                or checkpoint.get("weights_sha256") != W000_WEIGHTS_SHA256
                or checkpoint.get("forward_executed") is not False
                or cache_identity.get("state_sha256") != W000_STATE_SHA256
                or cache_identity.get("weights_sha256") != W000_WEIGHTS_SHA256):
            raise ValueError("Completed cache is not the canonical original W000")
        business.verify_raw_cache(raw_path, names, profile, metadata, cache_identity, audit)
        # We deliberately reuse the audited pixel hashes rather than decode pixels.
        # verify_raw_cache's structural/data identity check does not re-audit them.
        if setup["identity"]["stage1_evaluator_sha256"] != business.sha256_file(business.STAGE1_EVALUATOR):
            raise ValueError("Frozen scientific evaluator changed since Stage1")
        inputs.track(business.STAGE1_EVALUATOR)
        inputs.track(Path(business.__file__))
        inputs.track(Path(__file__))
        cases = list(inputs.lines(cases_path))
        image_rows = inputs.read(rows_path)
        if (any(case["image"] not in audit_rows for case in cases)
                or {row["image"] for row in image_rows} != set(names)
                or len(image_rows) != len(names)):
            raise ValueError("Stage1 cases/image rows escape or omit development")
        exclusions = collect_exposures(ROOT, setup_path, setup, names, inputs)
        report.update(feasibility(names, set(exclusions["excluded_groups"])))
        report["unresolved_exposures"] = exclusions["unresolved"]
        if exclusions["unresolved"] or not report["feasible"]:
            raise SelectionBlocked("Insufficient clean capacity or unresolved historic exposures")
        validation, reserved = validation_sample(names, set(exclusions["excluded_groups"]), seed=seed)
        candidates = [name for name in names if group_key(name) not in reserved]
        research, selection = research_sample(candidates, cases, seed=seed)
        fast = fast_sample(research, seed=seed)
        research_groups, validation_groups = set(map(group_key, research)), set(map(group_key, validation))
        if (research_groups & validation_groups
                or validation_groups & set(exclusions["excluded_groups"])
                or not set(fast) <= set(research)
                or tuple(map(len, (research, validation, fast))) != (1024, 1024, 128)):
            raise SelectionBlocked("Frozen split invariants failed")
        report.update(feasible=True, status="feasible", reserved_validation_groups=len(reserved),
                      research_groups=len(research_groups), validation_groups=len(validation_groups),
                      remaining_research_candidates=len(candidates))
        if not device.startswith("cuda:"):
            raise ValueError("Baseline IoU must use GPU; no CPU fallback")
        # Torch is used only for box IoU, never to load/construct/forward a model.
        import torch
        if not torch.cuda.is_available():
            raise ValueError("GPU unavailable for saved-prediction IoU")
        torch.empty(0, device=device)
        datasets, baselines, evidence = {}, {}, {}
        selected_union = set(research) | set(validation)
        for name in sorted(selected_union):
            label = Path(setup["identity"]["labels"]) / Path(name).with_suffix(".txt")
            inputs.track(label, audit_rows[name]["label_sha256"])
        raw_records = business.selected_records(raw_path, names)
        by_name = {row["image"]: row for row in raw_records}
        for split, selected in (("research1024", research), ("fast128", fast),
                                ("validation1024", validation)):
            records = [by_name[name] for name in selected]
            analysis = business.analyze_records(records, setup["identity"]["labels"], profile,
                                                selected, device, include_cases=split != "validation1024")
            scientific = business.scientific_metrics(
                records, setup["identity"]["labels"], profile, selected, device)
            baselines[split] = {
                "schema_version": 1, "version": "W000",
                "state_sha256": setup["identity"]["state_sha256"],
                "source": "saved_Stage1_post_topk_raw_predictions; no_model_inference",
                "raw_sha256": inputs.hashes[str(raw_path)], "iou_device": device,
                "eval_manifest_sha256": None, "eval_images": len(selected),
                "business": analysis["business"],
                "scientific": scientific,
                "user_thresholds@IoU.5": analysis["user_thresholds@IoU.5"],
                "scientific_conf0.2@IoU.5": analysis["scientific_conf0.2@IoU.5"],
                "comparability_note": NOTE,
            }
            baselines[split].update({key: scientific[key] for key in
                                    ("precision", "recall", "f1", "tp", "fp", "fn", "map50")
                                    if key in scientific})
            datasets[split] = {
                "manifest": str(output / (split + ".json")),
                "baseline": str(output / (split + "-baseline.json")),
                "count": len(selected), "names_sha256": business.json_sha256(selected),
                "group_keys": sorted(set(map(group_key, selected))),
                "summary": summary(selected, audit_rows, cases),
                "input_rows": [{key: audit_rows[name][key] for key in (
                    "image", "width", "height", "image_sha256", "image_pixels_sha256",
                    "label_sha256")} for name in selected],
                "exposure_scope": "research_allowed" if split != "validation1024" else "host_only",
            }
            if split == "research1024":
                evidence = {
                    "cases.jsonl": analysis["cases"], "images.json": analysis["image_rows"],
                    "predictions_raw.jsonl": records, "images_manifest.json": research,
                    "manifest.json": {
                        "schema_version": 1, "version": "W000", "images": len(research),
                        "state_sha256": setup["identity"]["state_sha256"],
                        "metric_scope": "business/user_thresholds@IoU.3",
                        "cases_file": str(output / "research-evidence/cases.jsonl"),
                        "images_file": str(output / "research-evidence/images.json"),
                        "raw_predictions_file": str(output / "research-evidence/predictions_raw.jsonl"),
                        "note": "Research ONLY. No Validation cases/images/raw predictions are mounted.",
                    },
                }
        inputs.verify()
        current_inventory = {str(path.resolve())
                             for known in exclusions["known_roots"]
                             for path in metadata_paths(Path(known))}
        if current_inventory != set(exclusions["metadata_inventory"]):
            raise SelectionBlocked("Historic exposure inventory changed during freeze")
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        report.update(status="blocked", reason=str(error))
        if not resuming:
            output.mkdir(mode=0o700)
        suffix = "-retry" if resuming else ""
        _write(output / ("feasibility" + suffix + ".json"), report)
        _write(output / ("input_hashes" + suffix + ".json"), inputs.hashes)
        if exclusions is not None:
            _write(output / ("exclusions" + suffix + ".json"), exclusions)
        raise SelectionBlocked(str(error) + "; diagnostics: " + str(output)) from error

    # Only publish after all checks/metrics succeed; manifest.json is the commit
    # marker. If interrupted before it, integration must reject the directory.
    if not resuming:
        output.mkdir(mode=0o700)
    for split, selected in (("research1024", research), ("fast128", fast),
                            ("validation1024", validation)):
        _write(output / (split + ".json"), selected)
        baselines[split]["eval_manifest_sha256"] = business.sha256_file(output / (split + ".json"))
        datasets[split]["manifest_sha256"] = baselines[split]["eval_manifest_sha256"]
        _write(output / (split + "-baseline.json"), baselines[split])
    research_dir = output / "research-evidence"
    research_dir.mkdir(mode=0o700)
    for filename, value in evidence.items():
        _write(research_dir / filename, value, jsonl=filename.endswith(".jsonl"))
    _write(output / "research-selection.json", selection)
    feasibility_file = output / ("feasibility-complete.json" if resuming else "feasibility.json")
    input_hashes_file = output / ("input_hashes-complete.json" if resuming else "input_hashes.json")
    _write(feasibility_file, report)
    exclusions_file = output / ("exclusions-complete.json" if (output / "exclusions.json").exists()
                                else "exclusions.json")
    _write(exclusions_file, exclusions)
    _write(input_hashes_file, inputs.hashes)
    _write(output / "profile.json", profile)
    manifest = {
        "schema_version": 1, "status": "frozen", "seed": seed, "source_split": "development8381",
        "stage1_setup": str(setup_path), "group_by": "lab.business.group_key",
        "group_key_source_sha256": business.sha256_file(Path(business.__file__)),
        "proposal_binding": binding, "datasets": datasets, "feasibility": report,
        "feasibility_file": str(feasibility_file), "input_hashes_file": str(input_hashes_file),
        "exclusions_file": str(exclusions_file),
        "preserved_blocked_diagnostics": resuming,
        "selection": {
            "research": "weighted_scored_round_robin_group/class/error/pixel_size/score_bin",
            "class_ranking_weights": {str(cls): class_weight(cls) for cls in range(20)},
            "error_ranking_weights": {"low_confidence_fn": 3, "class_confusion_fp": 3, "other": 1},
            "fast128": "research_only_filename_hash_group_round_robin",
            "validation": "clean_group_hash_capacity_DP_then_filename_hash_round_robin; no_error_selection",
            "metrics_weighted": False,
        },
        "integration": {
            "research_manifest": datasets["research1024"]["manifest"],
            "eval_manifest": datasets["fast128"]["manifest"],
            "eval_baseline": datasets["fast128"]["baseline"],
            "research_baseline": datasets["research1024"]["baseline"],
            "validation_manifest": datasets["validation1024"]["manifest"],
            "validation_baseline": datasets["validation1024"]["baseline"],
            "evidence_dir": str(research_dir), "profile": str(output / "profile.json"),
            "astra_allowed_files": [str(research_dir / name) for name in evidence],
            "host_only": ["manifest.json", "validation1024.json", "validation1024-baseline.json",
                          "exclusions.json", input_hashes_file.name, feasibility_file.name,
                          "input_hashes.json", "feasibility.json"],
            "gate": "Require frozen manifest and verify files SHA256; never mount whole freeze directory to Astra",
        },
        "audit_reuse_note": "Saved Stage1 pixel audit reused; selected label bytes verified. No new image/pixel audit.",
        "comparability_note": NOTE, "no_model_inference": True,
        "input_hashes_sha256": business.json_sha256(inputs.hashes),
        "helper_sha256": business.sha256_file(Path(__file__)),
        "files": {str(path): business.sha256_file(path)
                  for path in sorted(output.glob("*")) if path.is_file()},
    }
    manifest["files"].update({str(path): business.sha256_file(path)
                              for path in sorted(research_dir.iterdir())})
    _write(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-setup", type=Path, default=DEFAULT_SETUP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume-blocked", action="store_true",
                        help="Resume diagnostics-only directory; preserve every existing file")
    parser.add_argument("--diagnose", action="store_true", help="Read-only feasibility, no writes or GPU")
    args = parser.parse_args()
    if args.diagnose:
        result = diagnose(args.stage1_setup)
        print(json.dumps({key: value for key, value in result.items()
                          if key != "group_sizes"}, indent=2))
        return
    try:
        result = freeze(args.stage1_setup, args.output, args.device, resume_blocked=args.resume_blocked)
    except SelectionBlocked as error:
        parser.exit(2, str(error) + "\n")
    print(json.dumps({"status": result["status"], "output": str(args.output.resolve()),
                      "feasibility": {key: value for key, value in result["feasibility"].items()
                                      if key != "group_sizes"}}, indent=2))


if __name__ == "__main__":
    main()
