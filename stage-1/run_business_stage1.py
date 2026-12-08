#!/usr/bin/env python
"""W000 traffic Stage-1: full proposal development8381, four GPU raw exports.

No API, training, weight edit, registry initialization or ResearchWorkspace
construction. --prepare-only audits/manifests without loading a model or doing
inference. Completed outputs/caches are verified and reused, never overwritten.
Run with: env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD
          /absolute/project/yolo1/bin/python -I -B this_script [options]
"""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

STAGE1 = Path(__file__).resolve().parent
PROJECT = STAGE1.parent
STAGE2 = PROJECT / "stage-2-base"
PYTHON = PROJECT / "yolo1" / "bin" / "python"
EVALUATOR = STAGE2 / "evaluate_candidate.py"
FROZEN_STAGE1 = STAGE1 / "run_baseline.py"
WEIGHTS_SHA256 = "7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2"
STATE_SHA256 = "5d332956418d59a3533002e1480135b3cc50b46b989c01a87d43684feafb5b68"
STAGE1_SHA256 = "1a5834232c08221dc4e73af1308c66f4d8d1a038efe4cf2ead563b5416635432"
EVALUATOR_SHA256 = "0103ed842a73709c21de4fee0a13566b61ffcf6af1598bc0ed375421e207f802"
GPUS = ("0", "1", "2", "3")
REPORT_DEVICE = "cuda:0"
OWNER = {"tool": "traffic-business-stage1", "schema_version": 1}

# Import the new leaf module without importing lab.__init__/workspace. In
# particular --help and --prepare-only must not construct a model/workspace.
spec = importlib.util.spec_from_file_location("_traffic_business", STAGE2 / "lab" / "business.py")
business = importlib.util.module_from_spec(spec)
spec.loader.exec_module(business)


def ensure_json(path, value):
    """Create or compare, without rewriting any completed artifact."""
    path = Path(path)
    if path.exists():
        if business.canonical_json(business.read_json(path)) != business.canonical_json(value):
            raise ValueError(f"Existing artifact differs; use a fresh --output: {path}")
    else:
        business.write_json_new(path, value)
    return path


def ensure_jsonl(path, rows):
    path = Path(path)
    if path.exists():
        digest = hashlib.sha256()
        for row in rows:
            digest.update(business.canonical_json(row) + b"\n")
        if business.sha256_file(path) != digest.hexdigest():
            raise ValueError(f"Existing JSONL artifact differs: {path}")
    else:
        business.write_jsonl_new(path, rows)
    return path


@contextmanager
def output_lock(output):
    """Only adopt empty or tool-owned directories; reject symlinked outputs."""
    output = Path(output)
    if output.is_symlink():
        raise ValueError("Output directory must not be a symlink")
    output.mkdir(mode=0o700, parents=False, exist_ok=True)
    owner = output / ".business-stage1-owner.json"
    if any(output.iterdir()) and not owner.is_file():
        raise FileExistsError("Non-empty output is not owned by this tool; choose a fresh directory")
    descriptor = os.open(output / ".business.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This business Stage-1 output is locked by another process") from error
        ensure_json(owner, OWNER)
        yield output
    finally:
        os.close(descriptor)


def runtime_identity():
    return {
        "python": str(PYTHON), "python_version": sys.version,
        "python_binary_sha256": business.sha256_file(PYTHON),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("numpy", "torch", "ultralytics", "opencv-python", "scipy")},
        "physical_gpus": list(GPUS), "logical_device_per_process": "0",
        "host_report_device": REPORT_DEVICE, "host_physical_gpu": "0",
        "env_unset": ["PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD"],
        "python_flags": ["-I", "-B", "-u"],
    }


def clean_environment(output, gpu=None):
    environment = {key: os.environ[key] for key in
                   ("PATH", "HOME", "LANG", "LC_ALL", "TZ") if key in os.environ}
    environment.update({
        "YOLO_CONFIG_DIR": str(Path(output) / "runtime"),
        "MPLCONFIGDIR": str(Path(output) / "runtime" / "matplotlib"),
        "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false",
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": gpu if gpu is not None else "0",
    })
    return environment


def configure_host_runtime(output):
    runtime = output / "runtime"
    runtime.mkdir(exist_ok=True, mode=0o700)
    (runtime / "matplotlib").mkdir(exist_ok=True, mode=0o700)
    for key in ("PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD"):
        os.environ.pop(key, None)
    os.environ.update(clean_environment(output))


def evaluator_command(weights, images, labels, manifest, raw_path, profile):
    inference = profile["inference"]
    # Bind logical cuda:0 to this worker's assigned physical GPU before
    # Ultralytics select_device("0") rewrites CUDA_VISIBLE_DEVICES.
    bootstrap = (
        "import os,runpy,sys,torch; "
        "torch.cuda.init(); "
        "print('CUDA bound before predictor: physical=' + "
        "os.environ['CUDA_VISIBLE_DEVICES'], file=sys.stderr, flush=True); "
        "sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    return [
        "/usr/bin/env", "-u", "PYTHONPATH", "-u", "LD_LIBRARY_PATH", "-u", "LD_PRELOAD",
        str(PYTHON), "-I", "-B", "-u", "-c", bootstrap, str(EVALUATOR),
        "--weights", str(weights), "--images", str(images), "--labels", str(labels),
        "--stage1-evaluator", str(FROZEN_STAGE1),
        "--imgsz", *map(str, inference["imgsz"]),
        "--report-conf", "0.2", "--ap-conf", "0.001", "--nms-iou", "0.7",
        "--max-det", "300", "--device", "0", "--limit", "0",
        "--manifest", str(manifest), "--save-raw-predictions", str(raw_path),
    ]


def fixed_eval_names(names, limit=128):
    """Deterministic filename-group spread, independent of classes/errors."""
    from collections import defaultdict

    names = business.safe_names(names)
    if not 1 <= limit <= 128:
        raise ValueError("Fixed candidate-evaluation subset is limited to 128 images")
    groups = defaultdict(list)
    for name in names:
        groups[business.group_key(name)].append(name)
    order = sorted(groups, key=lambda group: business.json_sha256(["traffic-fixed-eval-v1", group]))
    for group in order:
        groups[group].sort(key=lambda name: business.json_sha256(["traffic-fixed-eval-v1", name]))
    selected, index = [], 0
    while len(selected) < min(limit, len(names)):
        for group in order:
            if index < len(groups[group]):
                selected.append(groups[group][index])
                if len(selected) == min(limit, len(names)):
                    break
        index += 1
    return selected


def checkpoint_identity(weights, profile):
    """One CPU checkpoint load/hash, never forward/export/initialize a registry."""
    import torch
    from ultralytics import YOLO

    if str(STAGE2) not in sys.path:
        sys.path.insert(0, str(STAGE2))
    from kernel import state

    torch.set_num_threads(2)
    model = YOLO(str(weights))
    if model.task != "detect" or model.model.is_fused() or not model.model.end2end:
        raise ValueError("W000 must retain the unfused end2end detection structure")
    names = model.names
    if type(names) is list:
        names = dict(enumerate(names))
    if {str(key): value for key, value in names.items()} != profile["checkpoint_names"]:
        raise ValueError("Checkpoint class map differs from profile; refusing ID remapping")
    canonical = model.model.float().cpu()
    tensors = {"param:" + name: value.detach().contiguous()
               for name, value in canonical.named_parameters()}
    tensors.update({"buffer:" + name: value.detach().contiguous()
                    for name, value in canonical.named_buffers()})
    actual = state.state_hash(tensors)
    if actual != STATE_SHA256 or business.sha256_file(weights) != WEIGHTS_SHA256:
        raise ValueError("Checkpoint file or canonical W000 SHA256 mismatch")
    return {
        "weights": str(weights), "weights_sha256": WEIGHTS_SHA256,
        "state_sha256": actual, "state_hash_source": "CPU unfused FP32 named parameters/buffers; kernel.state.state_hash",
        "names": {str(key): value for key, value in names.items()}, "forward_executed": False,
    }


def _new_attempt(parent, prefix):
    parent.mkdir(exist_ok=True, mode=0o700)
    for index in range(1, 10000):
        path = parent / f"{prefix}-{index:04d}"
        try:
            path.mkdir(mode=0o700)
            return path
        except FileExistsError:
            continue
    raise RuntimeError("Too many attempts; choose a fresh output")


def _validate_evaluator_result(result, raw_path, names, profile, identity, audit):
    expected_contract = {**profile["inference"], "device": "0"}
    if (result.get("weights_sha256") != identity["weights_sha256"]
            or result.get("images") != names or result.get("image_count") != len(names)
            or Path(result.get("raw_predictions_file") or "").resolve() != Path(raw_path).resolve()
            or result.get("weights") != identity["weights"]
            or business.canonical_json(result.get("contract")) != business.canonical_json(expected_contract)):
        raise ValueError("Evaluator checkpoint/manifest/runtime contract mismatch")
    wanted = set(names)
    gt_count = sum(sum(row["instances_per_class"]) for row in audit["rows"] if row["image"] in wanted)
    if result.get("ground_truth") != gt_count:
        raise ValueError("Evaluator ground-truth count differs from audited annotations")
    records = business.selected_records(raw_path, names)
    if [record["image"] for record in business.iter_records(raw_path)] != names:
        raise ValueError("Evaluator raw record order differs from its assigned manifest")
    digest = hashlib.sha256()
    for record in records:
        detections = [row for row in record["detections"] if row[4] >= 0.2]
        digest.update(business.canonical_json({"image": record["image"], "detections": detections}) + b"\n")
    if result.get("detections_sha256") != digest.hexdigest():
        raise ValueError("Evaluator report detections digest does not agree with raw export")
    business.canonical_json(result["metrics"])  # Reject NaN/infinite metrics.


def _verify_shard(attempt, names, profile, identity, audit):
    verified = business.read_json(attempt / "verified.json")
    business.verify_artifact_files(verified["files"], attempt)
    raw_path = attempt / "raw_predictions.jsonl"
    result = business.read_json(attempt / "result.json")
    _validate_evaluator_result(result, raw_path, names, profile, identity, audit)
    business.verify_raw_cache(raw_path, names, profile, verified, identity, audit)
    command = business.read_json(attempt / "command.json")
    expected = evaluator_command(
        identity["weights"], identity["images"], identity["labels"],
        Path(verified["manifest"]), raw_path, profile)
    if (business.read_json(verified["manifest"]) != names
            or command.get("manifest_sha256") != business.sha256_file(verified["manifest"])
            or command.get("argv") != expected or command.get("physical_gpu") != verified.get("physical_gpu")
            or command.get("environment") != clean_environment(Path(identity["output"]), verified["physical_gpu"])):
        raise ValueError("Verified shard launch command/environment mismatch")
    return verified


def _stop_processes(processes):
    # Only process groups started by this invocation, never existing GPU jobs.
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def export_shards(output, weights, images, labels, names, profile, identity, audit, checkpoint):
    """At most four independent evaluator processes, one physical GPU each."""
    cache, jobs, completed = output / "cache", [], []
    cache.mkdir(exist_ok=True, mode=0o700)
    for index, gpu in enumerate(GPUS):
        shard_names = names[index::4]
        manifest = output / f"shard_{index}.json"
        ensure_json(manifest, shard_names)
        parent = cache / f"gpu_{gpu}"
        parent.mkdir(exist_ok=True, mode=0o700)
        verified_attempts = sorted(path for path in parent.iterdir()
                                   if path.is_dir() and (path / "verified.json").is_file())
        if verified_attempts:
            completed.append(_verify_shard(verified_attempts[0], shard_names, profile, identity, audit))
            continue
        attempt = _new_attempt(parent, "attempt")
        command = evaluator_command(weights, images, labels, manifest,
                                    attempt / "raw_predictions.jsonl", profile)
        environment = clean_environment(output, gpu)
        ensure_json(attempt / "command.json", {
            "argv": command, "environment": environment, "physical_gpu": gpu,
            "manifest_sha256": business.sha256_file(manifest),
        })
        jobs.append((gpu, shard_names, manifest, attempt, command, environment))
    processes, streams = [], []
    old_term = None
    try:
        if jobs:
            def stop_handler(signum, frame):
                raise KeyboardInterrupt(f"Business Stage-1 received signal {signum}")

            old_term = signal.signal(signal.SIGTERM, stop_handler)
        for gpu, _, _, attempt, command, environment in jobs:
            stdout = (attempt / "result.json").open("x", encoding="utf-8")
            stderr = (attempt / "stderr.log").open("x", encoding="utf-8")
            streams.extend((stdout, stderr))
            process = subprocess.Popen(
                command, env=environment, cwd=str(STAGE2), stdout=stdout, stderr=stderr,
                start_new_session=True,
            )
            processes.append(process)
            print(f"GPU {gpu}: pid={process.pid}, fresh attempt={attempt}", file=sys.stderr, flush=True)
        while processes:
            codes = [process.poll() for process in processes]
            if any(code is not None and code != 0 for code in codes):
                raise RuntimeError("An evaluator shard failed; see fresh attempt stderr.log; no final metrics")
            if all(code == 0 for code in codes):
                break
            time.sleep(1)
        for stream in streams:
            stream.close()
        for gpu, shard_names, manifest, attempt, _, _ in jobs:
            result = business.read_json(attempt / "result.json")
            raw_path = attempt / "raw_predictions.jsonl"
            _validate_evaluator_result(result, raw_path, shard_names, profile, identity, audit)
            metadata = {
                "schema_version": 1, "status": "verified_complete", "identity": identity,
                "physical_gpu": gpu, "manifest": str(manifest),
                "names_sha256": business.json_sha256(shard_names),
                "raw_sha256": business.sha256_file(raw_path), "checkpoint": checkpoint,
                "files": {str(attempt / filename): business.sha256_file(attempt / filename)
                          for filename in ("command.json", "raw_predictions.jsonl", "result.json", "stderr.log")},
            }
            business.verify_raw_cache(raw_path, shard_names, profile, metadata, identity, audit)
            business.write_json_new(attempt / "verified.json", metadata)
            completed.append(metadata)
    except BaseException:
        _stop_processes(processes)
        raise
    finally:
        for stream in streams:
            stream.close()
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
    return sorted(completed, key=lambda row: int(row["physical_gpu"]))


def verify_merged_cache(cache_dir, names, profile, identity, audit):
    cache_dir = Path(cache_dir).resolve()
    metadata = business.read_json(cache_dir / "cache.json")
    raw_path = cache_dir / "raw_predictions.jsonl"
    expected_identity = {key: value for key, value in identity.items() if key != "output"}
    if metadata.get("raw_predictions") != str(raw_path):
        raise ValueError("Merged cache points outside its bundle")
    business.verify_artifact_files(metadata["files"], cache_dir)
    checkpoint = metadata.get("checkpoint", {})
    if (checkpoint.get("weights_sha256") != WEIGHTS_SHA256
            or checkpoint.get("state_sha256") != STATE_SHA256
            or checkpoint.get("forward_executed") is not False):
        raise ValueError("Cache has no verified canonical W000 provenance")
    business.verify_raw_cache(raw_path, names, profile, metadata, expected_identity, audit)
    return metadata


def merge_shards(output, shards, names, profile, identity, audit, checkpoint):
    cache = output / "cache"
    for path in sorted(cache.glob("merged-*")):
        if (path / "cache.json").is_file():
            return verify_merged_cache(path, names, profile, identity, audit)
    merged = _new_attempt(cache, "merged")
    raw_path = merged / "raw_predictions.jsonl"
    # Stream the four manifests back into original development order. This
    # also makes tied-confidence global AP deterministic across resumes.
    sources = [next(Path(name) for name in shard["files"]
                    if Path(name).name == "raw_predictions.jsonl") for shard in shards]
    iterators = [iter(business.iter_records(path)) for path in sources]
    with business.new_file(raw_path) as stream:
        try:
            for index, name in enumerate(names):
                record = next(iterators[index % 4], None)
                if record is None or record["image"] != name:
                    raise ValueError("Shard does not cover its manifest in original order")
                stream.write(business.canonical_json(record).decode("utf-8") + "\n")
            if any(next(iterator, None) is not None for iterator in iterators):
                raise ValueError("Shard contains extra records")
        finally:
            for iterator in iterators:
                iterator.close()
    metadata = {
        "schema_version": 1, "status": "verified_complete",
        "identity": {key: value for key, value in identity.items() if key != "output"},
        "names_sha256": business.json_sha256(names),
        "raw_predictions": str(raw_path), "raw_sha256": business.sha256_file(raw_path),
        "files": {str(raw_path): business.sha256_file(raw_path)}, "checkpoint": checkpoint,
        "source": "four_verified_evaluate_candidate_shards; post_topk_raw",
        "source_shards": [{"gpu": shard["physical_gpu"], "raw_sha256": shard["raw_sha256"],
                           "manifest_sha256": business.sha256_file(shard["manifest"])} for shard in shards],
        "raw_candidate_note": business.RAW_NOTE,
    }
    business.verify_raw_cache(raw_path, names, profile, metadata, metadata["identity"], audit)
    business.write_json_new(merged / "cache.json", metadata)
    return metadata


def _compact(analysis):
    return {key: value for key, value in analysis.items() if key not in {"cases", "image_rows", "source"}}


def _baseline(scientific, analysis, manifest, image_count):
    fixed = scientific["fixed_confidence"]
    return {
        "version": "W000", "weights_sha256": WEIGHTS_SHA256, "state_sha256": STATE_SHA256,
        "precision": fixed["precision_micro"], "recall": fixed["recall_micro"],
        "f1": fixed["f1_micro"], "tp": fixed["tp"], "fp": fixed["fp"], "fn": fixed["fn"],
        "map50": scientific["map50"], "map50_95": scientific["map50_95"],
        "business": analysis["business"], "images": image_count,
        "manifest_sha256": business.sha256_file(manifest),
        "metric_scope": f"development_fixed_{image_count}" if image_count <= 128 else f"development{image_count}",
        "source": "same_verified_low_confidence_raw; per_image_frozen_matching; no_shard_AP_average",
        "not_holdout": True,
    }


def finish_reports(output, names, profile, identity, audit, merged, checkpoint, args):
    raw_path = Path(merged["raw_predictions"])
    analysis = business.analyze_records(
        business.iter_records(raw_path), args.labels, profile, names, device=REPORT_DEVICE)
    scientific = business.scientific_metrics(
        business.iter_records(raw_path), args.labels, profile, names, device=REPORT_DEVICE)
    fixed = scientific["fixed_confidence"]
    frozen_counts = analysis["scientific_conf0.2@IoU.5"]
    if any(fixed[key] != frozen_counts[key] for key in ("tp", "fp", "fn")):
        raise ValueError("Frozen scientific AP/fixed-count pipeline disagrees with offline analysis")
    selection = business.select_research_subset(
        analysis, profile, limit=args.research_size, case_limit=args.case_limit)
    research_manifest = ensure_json(output / "research_manifest.json", selection["images"])
    selection_path = ensure_json(output / "research_selection.json", selection)
    eval_manifest = output / "eval_manifest.json"
    eval_names = business.safe_names(business.read_json(eval_manifest))
    eval_records = business.selected_records(raw_path, eval_names)
    eval_analysis = business.analyze_records(
        eval_records, args.labels, profile, eval_names, device=REPORT_DEVICE, include_cases=False)
    eval_scientific = business.scientific_metrics(
        eval_records, args.labels, profile, eval_names, device=REPORT_DEVICE)
    baseline = _baseline(eval_scientific, eval_analysis, eval_manifest, len(eval_names))
    development_baseline = _baseline(scientific, analysis, output / "development_manifest.json", len(names))
    evidence_root = output / "evidence"
    evidence_root.mkdir(exist_ok=True, mode=0o700)
    evidence = None
    for path in sorted(evidence_root.glob("page-0000-*")):
        if (path / "manifest.json").is_file():
            evidence = business.write_evidence(
                raw_path, selection["images"], args.labels, path, profile, STATE_SHA256,
                device=REPORT_DEVICE, images_dir=args.images, selection=selection)
            break
    if evidence is None:
        path = _new_attempt(evidence_root, "page-0000")
        evidence = business.write_evidence(
            raw_path, selection["images"], args.labels, path, profile, STATE_SHA256,
            device=REPORT_DEVICE, images_dir=args.images, selection=selection)
    report_path = output / "report.json"
    scientific_path = ensure_json(output / "scientific_metrics.json", scientific)
    cases_path = ensure_jsonl(output / "cases.jsonl", analysis["cases"])
    images_path = ensure_json(output / "image_rows.json", analysis["image_rows"])
    baseline_path = ensure_json(output / "baseline_fixed128.json", baseline)
    comparisons = [
        {"scope": key, **{metric: analysis[key][metric] for metric in
                         ("precision", "recall", "f1", "tp", "fp", "fn", "matching", "matching_iou")}}
        for key in ("scientific_conf0.2@IoU.5", "scientific_conf0.2_business_classes@IoU.5",
                    "user_thresholds@IoU.5", "user_thresholds@IoU.5_confidence_first", "business")
    ]
    report = {
        "schema_version": 1, "status": "complete", "version": "W000",
        "population": identity["split"], "image_count": len(names),
        "cache_verification": {"status": "verified_complete", "source": merged["source"],
                               "raw_sha256": merged["raw_sha256"], "data_sha256": audit["data_sha256"]},
        "aggregate": _compact(analysis), "scientific": scientific,
        "report_device": REPORT_DEVICE,
        "computation_note": "帧IoU使用宿主GPU0；冻结匹配、科研AP与汇总仍为CPU/NumPy，JPEG仅host render。",
        "comparison": comparisons,
        "comparison_note": (
            "科研all20另含class19；阈值效应应对比相同业务类的conf.2与user_thresholds@IoU.5。"
            "原匹配与confidence-first@IoU.5的差异是匹配算法效应；"
            "confidence-first的IoU.5与业务IoU.3差异才是IoU效应。权重不改变metrics。"
        ),
        "cases_file": str(cases_path), "image_rows_file": str(images_path),
        "research_selection": selection, "evidence": str(Path(evidence["cases_file"]).parent / "manifest.json"),
        "baseline": baseline, "development_baseline": development_baseline,
        "profile": profile, "holdout_note": audit["split_binding"]["holdout_note"],
        "raw_candidate_note": business.RAW_NOTE,
    }
    ensure_json(report_path, report)
    # Recheck ALL development pixels/labels and the checkpoint after exports,
    # analysis and rendering. Nothing from excluded splits is decoded/hashed.
    after = business.audit_manifest(names, args.images, args.labels)
    if after["data_sha256"] != audit["data_sha256"] or business.sha256_file(args.weights) != WEIGHTS_SHA256:
        raise ValueError("Development input or checkpoint changed; no successful setup may be published")
    for path, expected in ((FROZEN_STAGE1, STAGE1_SHA256), (EVALUATOR, EVALUATOR_SHA256)):
        if business.sha256_file(path) != expected:
            raise ValueError("Frozen evaluation code changed during the run")
    artifacts = [
        output / "prepared.json", output / "audit.json", output / "profile.json",
        output / "development_manifest.json", eval_manifest, output / "eval_selection.json",
        research_manifest, selection_path, report_path, scientific_path, cases_path,
        images_path, baseline_path, output / "checkpoint.json", output / "raw_cache.json",
        raw_path, raw_path.parent / "cache.json", Path(evidence["cases_file"]).parent / "manifest.json",
    ]
    files = {str(path): business.sha256_file(path) for path in artifacts}
    files.update(evidence["files"])
    setup = {
        "schema_version": 1, "status": "complete", "version": "W000", "identity": identity,
        "raw_predictions": str(raw_path), "raw_cache_metadata": str(raw_path.parent / "cache.json"),
        "profile": str(output / "profile.json"), "development_manifest": str(output / "development_manifest.json"),
        "research_manifest": str(research_manifest), "eval_manifest": str(eval_manifest),
        "development_manifest_sha256": business.sha256_file(output / "development_manifest.json"),
        "research_manifest_sha256": business.sha256_file(research_manifest),
        "eval_manifest_sha256": business.sha256_file(eval_manifest), "eval_manifest_images": len(eval_names),
        "report": str(report_path), "cases": str(cases_path), "image_rows": str(images_path),
        "evidence": str(Path(evidence["cases_file"]).parent / "manifest.json"),
        "evidence_dir": str(Path(evidence["cases_file"]).parent),
        "scientific_metrics": str(scientific_path), "baseline": baseline,
        "development_baseline": development_baseline, "checkpoint": checkpoint,
        "files": files, "notes": profile["notes"],
    }
    business.write_json_new(output / "setup.json", setup)  # Success marker written LAST.
    return setup


def verify_setup(output, identity, names, profile, audit):
    setup = business.read_json(output / "setup.json")
    if setup.get("status") != "complete" or setup.get("identity") != identity:
        raise ValueError("Completed setup identity differs; refusing overwrite/reuse")
    # Raw may be an explicitly supplied external verified cache; all other
    # artifacts must remain under this output.
    raw = Path(setup["raw_predictions"])
    external = {str(raw), str(raw.parent / "cache.json")}
    local = {key: value for key, value in setup["files"].items() if key not in external}
    business.verify_artifact_files(local, output)
    verify_merged_cache(raw.parent, names, profile, identity, audit)
    if (business.sha256_file(raw) != setup["files"].get(str(raw))
            or business.sha256_file(raw.parent / "cache.json") != setup["files"].get(str(raw.parent / "cache.json"))):
        raise ValueError("Completed setup cache bundle hash mismatch")
    if (setup.get("eval_manifest_images") != 128
            or business.sha256_file(setup["eval_manifest"]) != setup["eval_manifest_sha256"]):
        raise ValueError("Completed fixed128 evaluation manifest mismatch")
    return setup


def run(args):
    if Path(sys.prefix).resolve() != (PROJECT / "yolo1").resolve():
        raise RuntimeError(f"Use the project interpreter with -I -B: {PYTHON}")
    output = args.output.absolute()
    if not output.parent.is_dir() or not output.resolve().is_relative_to(STAGE1):
        raise ValueError("--output must have an existing parent inside stage-1")
    for key in ("weights", "images", "labels", "proposal", "profile"):
        path = getattr(args, key).resolve()
        if not path.exists() or not path.is_relative_to(PROJECT):
            raise ValueError(f"{key} must exist inside the project: {path}")
        setattr(args, key, path)
    with output_lock(output):
        profile = business.load_profile(args.profile)
        if set(profile["thresholds"]) != {str(cls) for cls in range(19)}:
            raise ValueError("This W000 CLI requires all user-specified thresholds for classes0..18, none for19")
        names, binding = business.bind_development_manifest(args.proposal, args.manifest, expected_count=8381)
        if business.sha256_file(args.weights) != WEIGHTS_SHA256:
            raise ValueError("Require original W000 checkpoint SHA256")
        if (business.sha256_file(FROZEN_STAGE1) != STAGE1_SHA256
                or business.sha256_file(EVALUATOR) != EVALUATOR_SHA256):
            raise ValueError("Frozen evaluator hash mismatch; no existing source file will be modified")
        print("Auditing only development8381 full image/label/pixel SHA256; no inference yet",
              file=sys.stderr, flush=True)
        audit = business.audit_manifest(names, args.images, args.labels)
        audit["split_binding"] = binding
        identity = {
            "weights": str(args.weights), "weights_sha256": WEIGHTS_SHA256,
            "state_sha256": STATE_SHA256, "profile_sha256": business.json_sha256(profile),
            "profile_file_sha256": business.sha256_file(args.profile),
            "data_sha256": audit["data_sha256"], "names_sha256": business.json_sha256(names),
            "proposal_sha256": binding["proposal_sha256"],
            "proposal_file_sha256": binding["proposal_file_sha256"],
            "images": str(args.images), "labels": str(args.labels), "split": "development8381",
            "inference": profile["inference"], "runtime": runtime_identity(),
            "evaluator_sha256": EVALUATOR_SHA256, "stage1_evaluator_sha256": STAGE1_SHA256,
            "business_module_sha256": business.sha256_file(STAGE2 / "lab" / "business.py"),
            "cli_sha256": business.sha256_file(Path(__file__)), "output": str(output),
        }
        ensure_json(output / "profile.json", profile)
        ensure_json(output / "development_manifest.json", names)
        ensure_json(output / "audit.json", audit)
        for index in range(4):
            ensure_json(output / f"shard_{index}.json", names[index::4])
        eval_names = fixed_eval_names(names, 128)
        ensure_json(output / "eval_manifest.json", eval_names)
        ensure_json(output / "eval_selection.json", {
            "images": 128, "names_sha256": business.json_sha256(eval_names),
            "method": "traffic-fixed-eval-v1; filename-group round robin; no class/error preference",
            "scope": "development-derived fixed candidate evaluation; NOT holdout",
        })
        prepared = {
            "schema_version": 1, "status": "audited_not_inferred", "identity": identity,
            "research_size": args.research_size, "representative_case_limit": args.case_limit,
            "checkpoint_state_verification": "deferred CPU load until full run; file SHA already checked",
            "development_manifest": str(output / "development_manifest.json"),
            "eval_manifest": str(output / "eval_manifest.json"),
            "research_manifest": None, "raw_predictions": None, "baseline": None,
            "note": "prepare-only is input/manifest audit, not a scientific inference result",
        }
        ensure_json(output / "prepared.json", prepared)
        if (output / "setup.json").is_file():
            setup = verify_setup(output, identity, names, profile, audit)
            return {"status": "verified_reused", "setup": str(output / "setup.json"),
                    "report": setup["report"], "raw_predictions": setup["raw_predictions"]}
        if args.verify_only:
            raise ValueError("No completed setup.json to verify; --verify-only never launches inference")
        if args.prepare_only:
            return {"status": "prepared_only", "output": str(output),
                    "development_images": len(names), "data_sha256": audit["data_sha256"],
                    "manifest": str(output / "development_manifest.json"),
                    "eval_manifest": str(output / "eval_manifest.json"), "inference_started": False}
        configure_host_runtime(output)
        checkpoint = checkpoint_identity(args.weights, profile)
        ensure_json(output / "checkpoint.json", checkpoint)
        pointer = output / "raw_cache.json"
        if pointer.is_file():
            bundle = business.read_json(pointer)
            merged = verify_merged_cache(Path(bundle["raw_predictions"]).parent, names, profile, identity, audit)
            if bundle != merged:
                raise ValueError("Raw cache pointer differs from its completed bundle")
        elif args.reuse_cache is not None:
            merged = verify_merged_cache(args.reuse_cache, names, profile, identity, audit)
            ensure_json(pointer, merged)
        else:
            shards = export_shards(output, args.weights, args.images, args.labels,
                                   names, profile, identity, audit, checkpoint)
            merged = merge_shards(output, shards, names, profile, identity, audit, checkpoint)
            ensure_json(pointer, merged)
        setup = finish_reports(output, names, profile, identity, audit, merged, checkpoint, args)
        return {"status": "complete", "setup": str(output / "setup.json"),
                "report": setup["report"], "raw_predictions": setup["raw_predictions"],
                "development_images": len(names), "eval_images": 128}


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=("默认输出 stage-1/business-traffic-w000；四卡固定0,1,2,3，每卡batch1 FP32，"
                "conf0.001 maxdet300只导出post-topk。准备/复用不覆盖完成产物；"
                "损坏缓存失败关闭，未完成分片使用全新attempt。旧holdout不是全新盲测。"))
    parser.add_argument("--output", type=Path, default=STAGE1 / "business-traffic-w000",
                        help="工具专属全新或可验证复用的目录，必须位于stage-1且父目录已存在")
    parser.add_argument("--profile", type=Path, default=STAGE2 / "configs" / "traffic_business.json",
                        help="显式中文业务名称/用户逐类阈值/研究排序权重JSON")
    parser.add_argument("--proposal", type=Path, default=STAGE2 / "splits" / "proposal.json",
                        help="冻结引用的split proposal；只使用development8381，排除research/holdout")
    parser.add_argument("--manifest", type=Path,
                        help="可选纯JSON列表；必须逐项、逐序等于proposal development8381")
    parser.add_argument("--weights", type=Path, default=PROJECT / "checkpoint" / "last.pt",
                        help="仅允许SHA256一致的原W000权重；绝不修改/导出候选")
    parser.add_argument("--images", type=Path, default=PROJECT / "datasets" / "images" / "val_coco_part_4")
    parser.add_argument("--labels", type=Path, default=PROJECT / "datasets" / "labels" / "val_coco_part_4")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="只审计全dev数据hash并绑定manifest；不加载模型、不推理")
    mode.add_argument("--verify-only", action="store_true", help="只验证已完成setup/cache/产物；无完成setup则报错，不推理")
    parser.add_argument("--reuse-cache", type=Path,
                        help="复用本工具格式的已完成verified merged bundle目录（含cache.json）；拒绝旧partial conf.2缓存")
    parser.add_argument("--research-size", type=int, choices=(64, 128), default=128,
                        help="实际错误分布+客观正确对照的像素研究池上限；固定eval始终128且不偏向class11")
    parser.add_argument("--case-limit", type=int, default=64,
                        help="代表性错误案例上限（受研究池一半容量约束），默认64")
    return parser


def main():
    args = build_parser().parse_args()
    if not 1 <= args.case_limit <= 128:
        raise ValueError("--case-limit must be 1..128")
    result = run(args)
    print(business.canonical_json(result).decode("utf-8"), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print(f"business Stage-1 failed (no new successful setup): {error}", file=sys.stderr)
        sys.exit(1)
