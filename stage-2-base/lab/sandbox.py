"""Real OS-isolated research runtime: mount+net+PID namespaces, chroot, UID drop.

This is a deployment boundary, not a proof against kernel exploits or a hostile
host root. Any setup failure aborts the job; there is no direct-execution
fallback. Research code sees only /usr,/lib,/lib64,/yolo1,/research,/work,/out.
"""

from dataclasses import dataclass, field
import ast
import fcntl
import hashlib
import os
from pathlib import Path
import resource
import shlex
import shutil
import signal
import subprocess
import time

from kernel.common import canonical_json, sha256, sha256_file

from .captures import (
    MAX_CAPTURE_BYTES, MAX_CAPTURE_FILES, MAX_SELECTED_CAPTURES,
    _capture_id, _verified_artifact,
)

DEFAULT_TIMEOUT = 180
DEFAULT_CPU_SECONDS = 150
DEFAULT_MEMORY_BYTES = 32 * 1024 * 1024 * 1024
DEFAULT_FILE_BYTES = 256 * 1024 * 1024
DEFAULT_OUTPUT_FILES = 64


class SandboxError(RuntimeError):
    pass


@dataclass
class SandboxResult:
    job_id: str
    exit_code: int
    timed_out: bool
    stdout: str
    program_sha256: str
    program_path: str
    out_dir: str
    files: list = field(default_factory=list)
    seconds: float = 0.0


class LabSandbox:
    def __init__(self, root, *, yolo_env=None, kernel_dir=None, timeout=DEFAULT_TIMEOUT,
                 cpu_seconds=DEFAULT_CPU_SECONDS, memory_bytes=DEFAULT_MEMORY_BYTES,
                 file_bytes=DEFAULT_FILE_BYTES, max_output_files=DEFAULT_OUTPUT_FILES):
        if os.geteuid() != 0:
            raise SandboxError("Lab sandbox requires root to create namespaces")
        for tool in ("unshare", "chroot", "mount"):
            if shutil.which(tool) is None:
                raise SandboxError(f"Required isolation tool is missing: {tool}")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.yolo_env = Path(yolo_env or Path(__file__).resolve().parents[1].parent / "yolo1").resolve()
        self.kernel_dir = Path(kernel_dir or Path(__file__).resolve().parents[1] / "kernel").resolve()
        self.timeout = int(timeout)
        self.cpu_seconds = int(cpu_seconds)
        self.memory_bytes = int(memory_bytes)
        self.file_bytes = int(file_bytes)
        self.max_output_files = int(max_output_files)

    def stage(self, job_id, *, state_file, inputs, checkpoint=None, baseline=None,
              program_name="program.py", evidence_dir=None, evidence_version=None,
              data_programs=None, captures=None):
        """Create a research directory that is mounted read-only into the job."""
        job = self._job(job_id)
        research = job / "research"
        (research / "inputs").mkdir(parents=True, exist_ok=True)
        _link_or_copy(Path(state_file), research / "state.npz")
        for name, source in inputs.items():
            _link_or_copy(Path(source), research / "inputs" / (name + ".npy"))
        if checkpoint is not None:
            _link_or_copy(Path(checkpoint), research / "model.pt")
        if evidence_dir is not None:
            destination = research / "evidence"
            destination.mkdir(parents=True, exist_ok=True)
            for name in ("cases.jsonl", "images.json", "manifest.json",
                         "predictions.jsonl", "predictions_raw.jsonl", "images_manifest.json",
                         "paired_changes.jsonl", "paired_summary.json",
                         "prior_W070_changes.jsonl", "prior_W074_changes.jsonl"):
                source = Path(evidence_dir) / name
                if source.is_file():
                    shutil.copy2(source, destination / name)
        data_index = self._stage_data_programs(research, data_programs or [])
        capture_index = self._stage_captures(
            research, [] if captures is None else captures)
        (research / "lab_api.py").write_text(_LAB_API, encoding="utf-8")
        (research / "API.md").write_text(sdk_reference(), encoding="utf-8")
        (research / "api_example.py").write_text(SDK_EXAMPLE, encoding="utf-8")
        shutil.copytree(self.kernel_dir, research / "kernel", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        (research / "manifest.json").write_text(canonical_json({
            "state": "state.npz",
            "model": "model.pt" if checkpoint is not None else None,
            "inputs": sorted(inputs),
            "baseline": baseline or {},
            "program": program_name,
            "evidence": "evidence" if evidence_dir is not None else None,
            "evidence_version": evidence_version,
            "data_programs": data_index,
            "captures": capture_index,
        }).decode("utf-8"), encoding="utf-8")
        for path in research.rglob("*"):
            path.chmod(0o755 if path.is_dir() else
                       0o444 if research / "captures" in path.parents else 0o644)
        research.chmod(0o755)
        return research

    def _stage_data_programs(self, research, programs):
        """Copy registered data-program artifacts into the read-only research tree."""
        destination = research / "data_programs"
        destination.mkdir(parents=True, exist_ok=True)
        index, total = [], 0
        for program in programs:
            try:
                program_id = int(program["id"])
            except (KeyError, TypeError, ValueError):
                continue
            root = Path(program.get("root") or "").resolve()
            if not program.get("root") or not root.is_dir():
                continue
            directory = destination / str(program_id)
            directory.mkdir(parents=True, exist_ok=True)
            copied = []
            for item in program.get("files", []):
                relative = Path(item.get("name", ""))
                if (not relative.name or relative.is_absolute() or ".." in relative.parts):
                    raise SandboxError("Unsafe data-program artifact path")
                source = (root / relative).resolve()
                if root not in source.parents:
                    raise SandboxError("Data-program artifact escapes its root")
                if not source.is_file():
                    raise SandboxError("Registered data-program artifact is missing")
                if item.get("sha256") and sha256_file(source) != item["sha256"]:
                    raise SandboxError("Registered data-program artifact changed")
                size = source.stat().st_size
                total += size
                if total > 512 * 1024 * 1024:
                    raise SandboxError("Data-program artifacts exceed the staging limit")
                target = directory / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                copied.append({"name": str(relative), "bytes": size})
            (directory / "manifest.json").write_text(canonical_json({
                "id": program_id, "name": program.get("name"),
                "description": program.get("description"),
                "job_id": program.get("job_id"), "author": program.get("author"),
                "files": copied,
            }).decode("utf-8"), encoding="utf-8")
            index.append({"id": program_id, "name": program.get("name"),
                          "description": program.get("description"),
                          "author": program.get("author"),
                          "files": [item["name"] for item in copied]})
        (destination / "index.json").write_text(
            canonical_json(index).decode("utf-8"), encoding="utf-8")
        return index

    def _stage_captures(self, research, captures):
        """Copy only CaptureStore.select() results, never raw tool arguments.

        Verify both source and copy so a change after selection cannot enter the
        read-only job. No hard links to the host's registered artifacts are used.
        """
        if (not isinstance(captures, (list, tuple))
                or len(captures) > MAX_SELECTED_CAPTURES):
            raise SandboxError("Select at most eight captures for staging")
        destination = research / "captures"
        if destination.is_symlink():
            raise SandboxError("Capture staging directory cannot be a symlink")
        index, ids, total, count = [], set(), 0, 0
        try:
            if destination.exists():
                shutil.rmtree(destination)
            destination.mkdir(parents=True, mode=0o755)
            for capture in captures:
                if type(capture) is not dict:
                    raise ValueError("Invalid capture selection")
                capture_id = _capture_id(capture.get("id"))
                if capture_id in ids:
                    raise ValueError("Duplicate capture selection")
                ids.add(capture_id)
                root = capture.get("root")
                if not isinstance(root, (str, os.PathLike)) or not root:
                    raise ValueError("Missing capture root")
                files = capture.get("files")
                if type(files) is not list or not files:
                    raise ValueError("Capture selection has no files")
                directory = destination / capture_id
                directory.mkdir(mode=0o755)
                copied, names = [], set()
                for item in files:
                    source = _verified_artifact(root, item)
                    if item["name"] in names:
                        raise ValueError("Duplicate capture artifact name")
                    names.add(item["name"])
                    total += item["bytes"]
                    count += 1
                    if total > MAX_CAPTURE_BYTES or count > MAX_CAPTURE_FILES:
                        raise SandboxError("Capture artifacts exceed the staging limit")
                    if any(key in capture and capture[key] != item[key]
                           for key in ("version", "state_sha256", "mode")):
                        raise ValueError("Capture selection provenance mismatch")
                    target = directory / item["name"]
                    target.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
                    shutil.copyfile(source, target)
                    _verified_artifact(directory, item)
                    target.chmod(0o444)
                    copied.append(dict(item))
                metadata = {key: value for key, value in capture.items() if key != "root"}
                metadata["files"] = copied
                manifest = directory / "manifest.json"
                manifest.write_text(canonical_json(metadata).decode("utf-8"), encoding="utf-8")
                manifest.chmod(0o444)
                index.append(metadata)
            manifest = destination / "index.json"
            manifest.write_text(canonical_json(index).decode("utf-8"), encoding="utf-8")
            manifest.chmod(0o444)
        except BaseException as exc:
            shutil.rmtree(destination, ignore_errors=True)
            if isinstance(exc, (OSError, ValueError, TypeError, KeyError)):
                raise SandboxError("Invalid capture artifacts: " + str(exc)) from exc
            raise
        return index

    def run(self, job_id, program, *, timeout=None):
        if not isinstance(program, str) or not program.strip():
            raise SandboxError("Program must be nonempty text")
        if len(program.encode("utf-8")) > 65536 or "\x00" in program:
            raise SandboxError("Program exceeds 64 KiB or contains NUL")
        job = self._job(job_id)
        uid, lock_fd = self._allocate_uid()
        try:
            return self._run_with_uid(job_id, job, program, uid, timeout)
        finally:
            os.close(lock_fd)

    def _allocate_uid(self):
        """Hold an exclusive lock so concurrent jobs never share a UID."""
        directory = self.root / "uids"
        directory.mkdir(exist_ok=True, mode=0o700)
        for uid in range(61000, 65000):
            descriptor = os.open(directory / f"{uid}.lock", os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return uid, descriptor
            except BlockingIOError:
                os.close(descriptor)
        raise SandboxError("No free sandbox UID")

    def _run_with_uid(self, job_id, job, program, uid, timeout):
        for name in ("work", "out"):
            path = job / name
            path.mkdir(parents=True, exist_ok=True)
            os.chown(path, uid, uid)
            path.chmod(0o700)
        program_path = job / "work" / "program.py"
        program_path.write_text(program, encoding="utf-8")
        os.chown(program_path, uid, uid)
        program_path.chmod(0o600)
        digest = sha256(program.encode("utf-8"))
        programs = self.root / "programs"
        programs.mkdir(exist_ok=True, mode=0o700)
        (programs / (digest + ".py")).write_text(program, encoding="utf-8")

        tree = job / "root"
        self._build_tree(tree, job, uid)
        bootstrap = job / "bootstrap.sh"
        bootstrap.write_text(self._bootstrap(tree, job, uid), encoding="utf-8")
        bootstrap.chmod(0o700)
        log_path = job / "run.log"
        started = time.monotonic()
        timed_out = False
        with log_path.open("wb") as log:
            process = subprocess.Popen(
                ["unshare", "--mount", "--net", "--pid", "--fork", "--propagation", "private",
                 "/bin/bash", str(bootstrap)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True,
                env=self._environment(),
                preexec_fn=self._limits,
            )
            try:
                code = process.wait(timeout=timeout or self.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                code = -signal.SIGKILL
                self._kill(process, uid)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            finally:
                self._kill(process, uid)
        seconds = time.monotonic() - started
        log_text = _read_bounded(log_path, 65536)
        files = self._collect(job / "out")
        shutil.rmtree(tree, ignore_errors=True)
        return SandboxResult(
            job_id=job_id, exit_code=code, timed_out=timed_out, stdout=log_text,
            program_sha256=digest, program_path=str(program_path), out_dir=str(job / "out"),
            files=files, seconds=round(seconds, 3),
        )

    def _job(self, job_id):
        if (not isinstance(job_id, str) or not job_id
                or len(job_id) > 64 or not all(c.isalnum() or c in "-_" for c in job_id)
                or not job_id[0].isalnum()):
            raise SandboxError("Unsafe job id")
        return self.root / "jobs" / job_id

    def _environment(self):
        return {
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": "/tmp",
            "USER": "researcher", "LOGNAME": "researcher", "TMPDIR": "/tmp",
            "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
            "YOLO_CONFIG_DIR": "/tmp/ultralytics", "MPLCONFIGDIR": "/tmp/matplotlib",
            "YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true",
        }

    def _limits(self):
        resource.setrlimit(resource.RLIMIT_CPU, (self.cpu_seconds, self.cpu_seconds + 10))
        resource.setrlimit(resource.RLIMIT_AS, (self.memory_bytes, self.memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (self.file_bytes, self.file_bytes))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))

    def _kill(self, process, uid):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        # The PID namespace normally reaps everything when PID1 exits. This scan
        # also covers a process that somehow left the group.
        for _ in range(3):
            found = False
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    status = (entry / "status").read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for line in status.splitlines():
                    if line.startswith("Uid:"):
                        if str(uid) in line.split()[1:]:
                            try:
                                os.kill(int(entry.name), signal.SIGKILL)
                                found = True
                            except OSError:
                                pass
                        break
            if not found:
                return
            time.sleep(0.05)

    def _build_tree(self, tree, job, uid):
        # Rebuild mount points every run; the namespace is destroyed on exit.
        shutil.rmtree(tree, ignore_errors=True)
        for name in ("usr", "lib", "lib64", "etc", "dev", "tmp", "yolo1", "research", "out", "work"):
            path = tree / name
            path.mkdir(parents=True, exist_ok=True)
        (tree / "etc" / "ld.so.conf.d").mkdir(exist_ok=True)
        for name in ("ld.so.cache", "ld.so.conf"):
            (tree / "etc" / name).touch()

    def _bootstrap(self, tree, job, uid):
        def q(path):
            return shlex.quote(str(path))

        lines = [
            "set -euo pipefail",
            "umask 077",
            f"mount --make-rprivate /",
            f"mount --bind /usr {q(tree/'usr')}",
            f"mount -o remount,bind,ro {q(tree/'usr')}",
            f"mount --bind /lib {q(tree/'lib')}",
            f"mount -o remount,bind,ro {q(tree/'lib')}",
            f"mount --bind /lib64 {q(tree/'lib64')}",
            f"mount -o remount,bind,ro {q(tree/'lib64')}",
            f"mount --bind /etc/ld.so.cache {q(tree/'etc'/'ld.so.cache')}",
            f"mount --bind /etc/ld.so.conf {q(tree/'etc'/'ld.so.conf')}",
            f"mount --bind /etc/ld.so.conf.d {q(tree/'etc'/'ld.so.conf.d')}",
            f"mount --bind {q(self.yolo_env)} {q(tree/'yolo1')}",
            f"mount -o remount,bind,ro {q(tree/'yolo1')}",
            f"mount --bind {q(job/'research')} {q(tree/'research')}",
            f"mount -o remount,bind,ro {q(tree/'research')}",
            f"mount --bind {q(job/'work')} {q(tree/'work')}",
            f"mount --bind {q(job/'out')} {q(tree/'out')}",
            f"mount -t tmpfs -o size=1g,nosuid,nodev,mode=1777 tmpfs {q(tree/'tmp')}",
            "mknod -m 666 {}/dev/null c 1 3".format(q(tree)),
            "mknod -m 666 {}/dev/zero c 1 5".format(q(tree)),
            "mknod -m 666 {}/dev/urandom c 1 9".format(q(tree)),
            "exec chroot --userspec={0}:{0} --groups={0} {1} /yolo1/bin/python -I -B /work/program.py".format(uid, q(tree)),
        ]
        return "\n".join(lines) + "\n"

    def _collect(self, out):
        if not out.is_dir():
            return []
        result, total = [], 0
        for path in sorted(out.rglob("*")):
            if len(result) >= self.max_output_files:
                break
            if path.is_symlink():
                raise SandboxError("Output contains a symlink; refusing to collect")
            if not path.is_file():
                continue
            size = path.stat().st_size
            total += size
            if size > self.file_bytes or total > self.file_bytes * 4:
                raise SandboxError("Output exceeds the collection limit")
            result.append({"name": str(path.relative_to(out)), "bytes": size,
                           "sha256": _sha256_file(path)})
        return result


def _link_or_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    target.chmod(0o644)


def _read_bounded(path, limit):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    return data[:limit].decode("utf-8", "replace")


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_LAB_API = '''"""Read exact state/inputs and write exact replacements inside the lab."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

sys.path.insert(0, "/research")
from kernel import state


def load_state():
    return state.load_archive("/research/state.npz")


def load_input(name):
    if name not in manifest()["inputs"]:
        raise ValueError("input was not selected for this job")
    array = np.load("/research/inputs/" + name + ".npy", allow_pickle=False)
    _record_read({"kind": "input", "image": name})
    return torch.from_numpy(array)


def manifest():
    return json.loads(Path("/research/manifest.json").read_text(encoding="utf-8"))


def list_data_programs():
    """Registered data programs copied read-only into this job."""
    path = Path("/research/data_programs/index.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def data_program_path(program_id, name):
    """Absolute path of one staged data-program artifact."""
    root = (Path("/research/data_programs") / str(int(program_id))).resolve()
    path = (root / name).resolve()
    if root not in path.parents:
        raise ValueError("artifact path escapes the data program")
    return path


def load_data_program(program_id, name):
    """Read a JSON/JSONL artifact into Python objects."""
    path = data_program_path(program_id, name)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    return json.loads(path.read_text(encoding="utf-8"))


def run_data_method(program_id, *, images, **parameters):
    """Execute a frozen researcher-authored solver on a new explicit batch.

    method.json names source_file and entrypoint (default solve). The function
    receives images=... and arbitrary parameters, and returns a dict containing
    artifacts: a list of files it has generated under /out. No solver is chosen
    or supplied by the host.
    """
    method = load_data_program(program_id, "method.json")
    source = data_program_path(program_id, method["source_file"])
    existing_outputs = {str(path.relative_to("/out")) for path in Path("/out").rglob("*")
                        if path.is_file()}
    spec = importlib.util.spec_from_file_location("_research_method_" + str(program_id), source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(source.parent))
    try:
        spec.loader.exec_module(module)
        value = getattr(module, method.get("entrypoint", "solve"))(images=list(images), **parameters)
    finally:
        sys.path.remove(str(source.parent))
    artifacts = []
    if not isinstance(value, dict) or not isinstance(value.get("artifacts"), list) or not value["artifacts"]:
        raise ValueError("method must return a nonempty artifacts list")
    for name in value["artifacts"]:
        if (name != Path(name).name or name in existing_outputs
                or not (Path("/out") / name).is_file()):
            raise ValueError("method artifacts must be existing plain output files")
        artifacts.append({"name": name, "sha256": hashlib.sha256(
            (Path("/out") / name).read_bytes()).hexdigest()})
    _record_read({"kind": "method", "method_id": int(program_id), "images": list(images),
                  "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "artifacts": artifacts})
    return value


def list_captures():
    """Metadata for registered activations copied read-only into this job."""
    path = Path("/research/captures/index.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def capture_path(capture_id, name):
    """Path of one explicitly selected capture artifact, never a host path."""
    if (not isinstance(capture_id, str)
            or re.fullmatch(r"c-[0-9a-f]{32}", capture_id) is None):
        raise ValueError("unsafe capture id")
    if not isinstance(name, str) or not name:
        raise ValueError("missing capture artifact name")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe capture artifact name")
    record = next((item for item in list_captures() if item["id"] == capture_id), None)
    if record is None or not any(item["name"] == name for item in record["files"]):
        raise ValueError("capture artifact was not selected for this job")
    root = (Path("/research/captures") / capture_id).resolve()
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError("capture artifact escapes its root or is missing")
    return path


def load_capture(capture_id, name):
    """Load an exact captured activation as a CPU tensor, without pickle."""
    array = np.load(capture_path(capture_id, name), allow_pickle=False)
    _record_read({"kind": "capture", "capture_id": capture_id, "name": name})
    return torch.from_numpy(array)


def decode_captured_head(head, boxes, logits, features):
    """CPU arithmetic using the bound head's actual decoder and postprocess.

    Pass complete dense captures and all feature levels. No detector forward.
    Returns native letterboxed xyxy, NOT original-image pixels. The caller must
    first verify capture image/version/state/mode provenance.
    """
    tensors = [boxes, logits, *features]
    if (len(features) != head.nl
            or any(not torch.is_tensor(t) or t.device.type != "cpu" for t in tensors)
            or head.stride.device.type != "cpu" or not head.end2end):
        raise ValueError("Require a CPU end2end head and all feature levels")
    count = sum(int(t.shape[-2] * t.shape[-1]) for t in features)
    batch = features[0].shape[0]
    if (boxes.shape != (batch, 4 * head.reg_max, count)
            or logits.shape != (batch, head.nc, count)
            or any(t.dtype != boxes.dtype or not torch.isfinite(t).all() for t in tensors)):
        raise ValueError("Dense capture shape/dtype/finite mismatch")
    saved = {name: head.__dict__.get(name) for name in ("shape", "anchors", "strides")}
    present = set(head.__dict__)
    try:
        head.shape = None
        decoded = head._inference({"boxes": boxes, "scores": logits, "feats": features})
        returned = head.postprocess(decoded.permute(0, 2, 1))
        return {"decoded": decoded, "returned": returned,
                "coordinate_space": "letterboxed_input_xyxy"}
    finally:
        for name, value in saved.items():
            if name in present:
                setattr(head, name, value)
            else:
                head.__dict__.pop(name, None)


def _record_read(value):
    # Standalone SDK inspection may have no /out; a real job always has it.
    if Path("/out").is_dir():
        with (Path("/out") / "research_reads.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, allow_nan=False) + "\\n")


@contextmanager
def track_modules(model, images, modules):
    """Track actual CPU forwards through selected modules for the current batch.

    Use model.model (the torch module), not the YOLO predictor wrapper. Return
    values/gradients are unchanged. Choose the layers and batch yourself.
    """
    named = dict(model.named_modules())
    chosen = list(modules)
    if any(name not in named for name in chosen):
        raise ValueError("track_modules needs exact torch named_modules names")
    def hook(name):
        def observed(module, inputs, output):
            for image in images:
                _record_read({"kind": "module", "image": image, "module": name})
        return observed
    handles = [named[name].register_forward_hook(hook(name)) for name in chosen]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def _research_artifact_name(artifact):
    """Normalize only a plain filename or the exact sandbox /out spelling."""
    if not isinstance(artifact, str):
        raise ValueError("Research artifact must be a plain filename or /out/<plainfile>")
    name = artifact[len("/out/"):] if artifact.startswith("/out/") else artifact
    if (not name or name in {".", ".."} or "/" in name
            or chr(92) in name or chr(0) in name):
        raise ValueError("Research artifact must be a plain filename or /out/<plainfile>")
    return name


def record_research_use(*, image, case_id, role, phase, modules, artifact,
                        measurements, metadata=None, method_id=None, candidate_file=None):
    """Call AFTER this case contributed to analysis/solve/selection/transfer.

    Loading inputs is not solving. Persist numerical results separately, and
    name the real modules used. artifact accepts a basename or /out/<plainfile>,
    recorded as a basename. The host checks provenance, not your algorithm.
    """
    artifact = _research_artifact_name(artifact)
    # Non-numeric context is preserved separately, never counted as a metric.
    import math
    import numbers
    numeric, context = {}, dict(metadata or {})
    for key, item in measurements.items():
        if isinstance(item, bool):
            context[key] = item
        elif isinstance(item, numbers.Real) and math.isfinite(float(item)):
            numeric[key] = float(item)
        else:
            context[key] = item
    json.dumps(context, allow_nan=False)
    value = {"image": image, "case_id": case_id, "role": role, "phase": phase,
             "modules": list(modules), "artifact": artifact,
             "measurements": numeric, "metadata": context}
    if method_id is not None:
        value["method_id"] = int(method_id)
    if candidate_file is not None:
        value["candidate_file"] = candidate_file
    with (Path("/out") / "research_usage.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\\n")


def save_replacements(tensors, path="/out/replacements.npz"):
    # Accept exact numeric NumPy results at the SDK boundary without silently
    # casting dtype/shape. Native archive and host submission validation remain.
    import numpy as np
    import torch
    converted = {}
    for key, value in tensors.items():
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "biufc":
                raise ValueError("Replacement array must have a numeric dtype")
            value = torch.from_numpy(value.copy(order="C"))
        converted[key] = value
    return state.save_archive(path, converted)


def save_tensors(tensors, path="/out/replacements.npz"):
    """Alias with an explicit name; the returned value is the archive SHA256."""
    return save_replacements(tensors, path)
'''


SDK_EXAMPLE = '''# Interface demonstration only: no optimizer, no detector forward, no candidate.
import sys
sys.path.insert(0, "/research")  # REQUIRED: lab_api is staged here, not pip-installed.
import lab_api as api
import hashlib, json
from pathlib import Path
import torch

state = api.load_state()  # NO version argument. Bound by run_research_program(version=...).
key = "param:model.23.one2one_cv3.0.2.weight"
weight = state[key]
assert weight.shape == (20, 256, 1, 1)
image = api.manifest()["inputs"][0]  # Explicit images=[...] at host call.
pixels = api.load_input(image)  # CPU Tensor; actual CHW/preprocessing from metadata.
cases = [json.loads(line) for line in Path("/research/evidence/cases.jsonl").read_text().splitlines()
         if line.strip() and json.loads(line)["image"] == image]
gt = next(row for row in cases if row.get("gt_box") is not None)
capture = next(row for row in api.list_captures()
               if any(f["image"] == image and f["module_slot"] == "model.19" for f in row["files"]))
file = next(f for f in capture["files"] if f["image"] == image and f["module_slot"] == "model.19")
activation = api.load_capture(capture["id"], file["name"])
source = api.data_program_path(61, "_source.py").read_text()  # Must stage data_program_ids=[61].
archive_sha = api.save_replacements({key: weight}, "/out/interface-only.npz")
report = {"tensor_key": key, "tensor_shape": list(weight.shape), "tensor_dtype": str(weight.dtype),
          "tensor_sha256": hashlib.sha256(weight.numpy().tobytes()).hexdigest(),
          "image": image, "input_shape": list(pixels.shape), "gt_box_original_xyxy": gt["gt_box"],
          "capture_id": capture["id"], "capture_version": capture["version"],
          "capture_shape": list(activation.shape), "capture_sha256": file["sha256"],
          "source61_sha256": hashlib.sha256(source.encode()).hexdigest(), "source61_lines": len(source.splitlines()),
          "archive_sha256": archive_sha, "inference_calls": 0, "candidate_submitted": False}
Path("/out/interface-report.json").write_text(json.dumps(report))
print(json.dumps(report))
'''


def sdk_reference():
    """Generate short signatures from the exact SDK source staged into real jobs."""
    signatures = []
    for node in ast.parse(_LAB_API).body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            signatures.append(f"- `{node.name}({ast.unparse(node.args)})`")
    return (
        "# Real research Python SDK\n\n"
        "Import: `import sys; sys.path.insert(0, '/research'); import lab_api as api`.\n"
        "`load_state()` EXISTS and returns dict[str, CPU torch.Tensor] with exact "
        "`param:`/`buffer:` keys. It accepts NO version parameter; the HOST "
        "`run_research_program(version='W000' or 'W078', images=[...], ...)` binds one version per job. "
        "To compare versions, use separate bound jobs and staged artifacts, or host read_tensor/compare_versions. "
        "Do not invent `load_state(version=...)` or copy long tensor arrays into code.\n\n"
        + "\n".join(signatures)
        + "\n\nSelect images explicitly (1–128); inputs are preprocessed CPU tensors, "
        "GT in evidence/cases.jsonl is ORIGINAL pixel xyxy. Check image metadata before mapping to features. "
        "Captures require host capture_ids=[...] and load_capture(id, file['name']); metadata "
        "gives version/state/source hash/shape/module_slot. A trailing [input] "
        "(optionally followed by a list index such as [0]) in module_slot "
        "identifies an input capture slot, not a module name: declare the exact bare module "
        "in record_research_use(modules=[...]) and track_modules. "
        "record_research_use artifact accepts a plain basename or exactly /out/<plainfile>; "
        "the SDK records the basename. Other absolute paths, subdirectories and traversal "
        "are rejected. Measurements still require finite numerical scalars and declared "
        "modules still require actual per-image hook/capture reads. "
        "Programs require data_program_ids=[61,...]; "
        "decode_captured_head uses the bound CPU head's actual decoder on complete captures. "
        "model.23 captures are native letterboxed xyxy; host predictions are original pixels. "
        "data_program_path reads source, load_data_program reads JSON, run_data_method only "
        "for programs with method.json and a real solve entrypoint. "
        "save_replacements saves exact tensors or numeric NumPy arrays without dtype/shape coercion. "
        "validate_replacement_archive then submit_replacements/evaluate_experiment_batch are HOST tools, "
        "GPU evaluation returns prediction_status(version)/list_cases(version,change)/read_case. "
        "Temporary activation intervention uses HOST case_intervention; parameters are in its declared schema. "
        "Sandbox is CPU-only/read-only /research, writable /out, no network/GPU; real captures/evaluation use host GPU.\n\n"
        "Exact working interface-only example: /research/api_example.py. "
        "Stage images=['20260814600546ra00000075.jpg'], capture_ids=['c-88b2811adc430273469304234cd1b943'], "
        "data_program_ids=[61]. Run example with run_research_program; it submits NO candidate. "
        "Source/hash/coords evidence is returned; this is NOT scientific progress.\n"
    )
