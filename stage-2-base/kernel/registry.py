"""Host-owned immutable W versions and exact, explicitly selected DAG merges."""

from collections.abc import Mapping
from pathlib import Path
import re

from .common import (
    IntegrityError, atomic_json, canonical_json, decode_json, flock,
    fsync_directory, is_sha256, read_json, safe_id, sha256, within,
)
from . import state


_FIELDS = frozenset({
    "schema", "id", "kind", "parents", "archive_sha256", "state_sha256",
    "architecture", "architecture_sha256", "roles", "changes", "noop",
    "merge_base", "selection", "metadata", "source", "journal_ref", "record_sha256",
})


class MergeConflict(ValueError):
    def __init__(self, keys):
        self.keys = tuple(sorted(keys))
        super().__init__("Explicit parent choices required for: " + ", ".join(self.keys))


def _version_id(value):
    safe_id(value)
    if re.fullmatch(r"W[0-9]{3,}", value) is None or value != f"W{int(value[1:]):03d}":
        raise ValueError("Invalid version identifier")
    return value


def _roles(keys, parameters, buffers):
    parameters, buffers = list(parameters), list(buffers)
    if (
        any(type(key) is not str for key in parameters + buffers)
        or len(set(parameters)) != len(parameters) or len(set(buffers)) != len(buffers)
        or set(parameters) & set(buffers) or set(parameters) | set(buffers) != set(keys)
    ):
        raise ValueError("Every state key must be exactly one parameter or buffer")
    return {"parameters": sorted(parameters), "buffers": sorted(buffers)}


def _changes(before, after, roles):
    changed = {
        key for key in after
        if key not in before or state.tensor_bytes(before[key]) != state.tensor_bytes(after[key])
    }
    return {
        role: sorted(changed & set(keys)) for role, keys in roles.items()
    }, changed


def _ancestors(records, version):
    seen, pending = set(), [version]
    while pending:
        version = pending.pop()
        if version not in seen:
            seen.add(version)
            pending.extend(parent["id"] for parent in records[version]["parents"])
    return seen


def _combined(parents, states, base, choices):
    if not isinstance(choices, Mapping) or set(choices) - set(states[base]):
        raise ValueError("Unknown merge selection key")
    if any(value not in parents for value in choices.values()):
        raise ValueError("Merge choices must select a supplied parent")
    result, selection, conflicts = {}, dict(choices), []
    for key, original in states[base].items():
        baseline_bytes = state.tensor_bytes(original)
        variants = {}
        for parent in parents:
            raw = state.tensor_bytes(states[parent][key])
            if raw != baseline_bytes:
                variants.setdefault(raw, parent)
        if key in choices:
            selected = choices[key]
        elif len(variants) > 1:
            conflicts.append(key)
            continue
        elif variants:
            selected = next(iter(variants.values()))
        else:
            selected = parents[0]
        result[key] = states[selected][key]
        if state.tensor_bytes(result[key]) != state.tensor_bytes(states[parents[0]][key]):
            selection[key] = selected
    if conflicts:
        raise MergeConflict(conflicts)
    return result, selection


class Registry:
    """No Adapter/API dependency and no implicit activation.

    commit(parent, full_state) stores only *exact replacements* relative to
    the first parent. Additional lineage parents never contribute tensors.
    combine() is the sole merge operation; differing edits require choices.
    Storage is host-owned. Hashes detect corruption, not a hostile host that
    rewrites the entire registry and all anchors.
    """

    RESERVED_FIELDS = _FIELDS

    def __init__(self, root, *, archive_limits=state.ArchiveLimits(), max_ancestry=10000):
        if type(max_ancestry) is not int or max_ancestry <= 0:
            raise ValueError("max_ancestry must be positive")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.versions = within(self.root, "versions")
        self.versions.mkdir(exist_ok=True)
        fsync_directory(self.root)
        fsync_directory(self.root.parent)
        self._lock = self.root / ".registry.lock"
        self.archive_limits = archive_limits
        self.max_ancestry = max_ancestry

    def _file(self, version, name):
        directory = self.versions / _version_id(version)
        if directory.is_symlink():
            raise IntegrityError("Version directories cannot be symlinks")
        path = within(directory, name)
        if (directory / name).is_symlink():
            raise IntegrityError("Version files cannot be symlinks")
        return path

    def _read_record(self, version):
        try:
            record = read_json(self._file(version, "record.json"))
            if type(record) is not dict or set(record) != _FIELDS:
                raise IntegrityError("Invalid version record schema")
            body = {key: value for key, value in record.items() if key != "record_sha256"}
            if not is_sha256(record["record_sha256"]) or sha256(canonical_json(body)) != record["record_sha256"]:
                raise IntegrityError("Version record hash mismatch")
            if (
                type(record["schema"]) is not int or record["schema"] != 1 or record["id"] != version
                or record["kind"] not in ("baseline", "replacement", "combine")
                or type(record["parents"]) is not list or type(record["noop"]) is not bool
                or type(record["changes"]) is not dict
                or set(record["changes"]) != {"parameters", "buffers"}
                or type(record["selection"]) is not dict
                or type(record["metadata"]) is not dict
                or any(not is_sha256(record[key]) for key in (
                    "archive_sha256", "state_sha256", "architecture_sha256",
                ))
            ):
                raise IntegrityError("Invalid version fields")
            parents = record["parents"]
            parent_ids = []
            for parent in parents:
                if (
                    type(parent) is not dict or set(parent) != {"id", "record_sha256"}
                    or not is_sha256(parent["record_sha256"])
                ):
                    raise IntegrityError("Invalid parent reference")
                parent_ids.append(_version_id(parent["id"]))
                if int(parent["id"][1:]) >= int(version[1:]):
                    raise IntegrityError("Parents must precede their child")
            if len(parent_ids) != len(set(parent_ids)):
                raise IntegrityError("Duplicate parents")
            if version == "W000":
                if record["kind"] != "baseline" or parents or record["noop"]:
                    raise IntegrityError("Invalid baseline")
            elif (
                not parents or record["kind"] == "baseline"
                or record["architecture"] is not None or record["roles"] is not None
            ):
                raise IntegrityError("Invalid replacement version")
            if record["kind"] == "combine":
                if len(parents) < 2:
                    raise IntegrityError("Combination requires multiple parents")
                _version_id(record["merge_base"])
            elif record["merge_base"] is not None or record["selection"]:
                raise IntegrityError("Unexpected merge fields")
            self._user_fields(record["metadata"], record["source"], record["journal_ref"])
            return record
        except (ValueError, TypeError, KeyError, OSError) as exc:
            raise IntegrityError("Invalid version record: " + version) from exc

    def _graph(self, target):
        records, pending = {}, [(_version_id(target), None)]
        while pending:
            version, expected = pending.pop()
            record = records.get(version)
            if record is None:
                record = self._read_record(version)
                records[version] = record
                if len(records) > self.max_ancestry:
                    raise IntegrityError("Ancestry size limit exceeded")
                pending.extend((p["id"], p["record_sha256"]) for p in record["parents"])
            if expected is not None and record["record_sha256"] != expected:
                raise IntegrityError("Ancestor record hash mismatch")
        if "W000" not in records:
            raise IntegrityError("Ancestry does not terminate at W000")
        states = {}
        architecture, roles = None, None
        for version in sorted(records, key=lambda item: int(item[1:])):
            record = records[version]
            try:
                payload = state.load_archive(
                    self._file(version, "state.npz"), limits=self.archive_limits,
                    expected_sha256=record["archive_sha256"],
                )
                if version == "W000":
                    architecture = record["architecture"]
                    state.validate(payload, architecture)
                    roles = _roles(
                        architecture, record["roles"]["parameters"], record["roles"]["buffers"],
                    )
                    if roles != record["roles"]:
                        raise IntegrityError("Invalid baseline role metadata")
                    before, full = {}, payload
                else:
                    before = states[record["parents"][0]["id"]]
                    if set(payload) - set(architecture):
                        raise IntegrityError("Unknown replacement keys")
                    state.validate(payload, {key: architecture[key] for key in payload})
                    full = dict(before)
                    full.update(payload)
                    if record["kind"] == "combine":
                        parents = [parent["id"] for parent in record["parents"]]
                        common = set.intersection(*(_ancestors(records, p) for p in parents))
                        if record["merge_base"] not in common:
                            raise IntegrityError("Merge base is not a common ancestor")
                        combined, selection = _combined(
                            parents, states, record["merge_base"], record["selection"],
                        )
                        if selection != record["selection"] or state.state_hash(combined) != state.state_hash(full):
                            raise IntegrityError("Combination does not match explicit selections")
                state.validate(full, architecture)
                changes, changed = _changes(before, full, roles)
                if (
                    record["changes"] != changes or set(payload) != changed
                    or (version != "W000" and record["noop"] != (not changed))
                    or record["architecture_sha256"] != sha256(canonical_json(architecture))
                    or record["state_sha256"] != state.state_hash(full)
                ):
                    raise IntegrityError("Resolved state/change metadata mismatch")
                states[version] = full
            except (ValueError, TypeError, KeyError, OSError) as exc:
                raise IntegrityError("Invalid resolved version: " + version) from exc
        return records, states, architecture, roles

    @staticmethod
    def _user_fields(metadata, source, journal_ref):
        metadata = {} if metadata is None else metadata
        if type(metadata) is not dict or set(metadata) & _FIELDS:
            raise ValueError("Metadata cannot override reserved record fields")
        if journal_ref is not None and (
            type(journal_ref) is not dict or set(journal_ref) != {"seq", "hash"}
            or type(journal_ref["seq"]) is not int or journal_ref["seq"] <= 0
            or not is_sha256(journal_ref["hash"])
        ):
            raise ValueError("journal_ref must contain a journal seq/hash receipt")
        return decode_json(canonical_json({
            "metadata": metadata, "source": source, "journal_ref": journal_ref,
        }))

    def _reserve(self, *, baseline=False):
        if baseline:
            version = "W000"
        else:
            occupied = [0]
            for path in self.versions.iterdir():
                if re.fullmatch(r"W[0-9]{3,}", path.name):
                    _version_id(path.name)
                    occupied.append(int(path.name[1:]))
            next_path = self.root / "next.json"
            if next_path.is_symlink():
                raise IntegrityError("Allocation counter cannot be a symlink")
            next_number = max(occupied) + 1
            if next_path.exists():
                counter = read_json(next_path)
                if (
                    type(counter) is not dict or set(counter) != {"next"}
                    or type(counter["next"]) is not int or counter["next"] <= 0
                ):
                    raise IntegrityError("Invalid version allocation counter")
                next_number = max(next_number, counter["next"])
            # Persist consumption before directory creation. Never decrement it.
            atomic_json(next_path, {"next": next_number + 1})
            version = f"W{next_number:03d}"
        (self.versions / version).mkdir()
        fsync_directory(self.versions)
        return version

    def _publish(self, full, before, architecture, roles, parents, kind, fields, *,
                 merge_base=None, selection=None):
        changes, changed = _changes(before, full, roles)
        version = self._reserve(baseline=kind == "baseline")
        archive_hash = state.save_archive(
            self._file(version, "state.npz"), {key: full[key] for key in changed},
            limits=self.archive_limits,
        )
        record = {
            "schema": 1, "id": version, "kind": kind,
            "parents": [{"id": p["id"], "record_sha256": p["record_sha256"]} for p in parents],
            "archive_sha256": archive_hash, "state_sha256": state.state_hash(full),
            "architecture": architecture if kind == "baseline" else None,
            "architecture_sha256": sha256(canonical_json(architecture)),
            "roles": roles if kind == "baseline" else None, "changes": changes,
            "noop": not changed if kind != "baseline" else False,
            "merge_base": merge_base, "selection": selection or {}, **fields,
        }
        record["record_sha256"] = sha256(canonical_json(record))
        if len(canonical_json(record)) + 1 > 4 * 1024 * 1024:
            raise ValueError("Version record size limit exceeded")
        # record.json is the commit marker. Failed/crashed directories stay spent.
        atomic_json(self._file(version, "record.json"), record, create=True)
        return version

    def initialize(self, tensors, *, parameter_keys, buffer_keys,
                   metadata=None, source=None, journal_ref=None):
        full = state.snapshot(tensors)
        architecture = state.architecture(full)
        roles = _roles(full, parameter_keys, buffer_keys)
        fields = self._user_fields(metadata, source, journal_ref)
        with flock(self._lock):
            return self._publish(full, {}, architecture, roles, [], "baseline", fields)

    def _load_parents(self, parents):
        if not parents or len(set(parents)) != len(parents):
            raise ValueError("Parents must be nonempty and unique")
        records, states = {}, {}
        architecture, roles = None, None
        for parent in parents:
            part_records, part_states, part_architecture, part_roles = self._graph(parent)
            if architecture is not None and (architecture != part_architecture or roles != part_roles):
                raise IntegrityError("Parent architectures differ")
            for version in records.keys() & part_records.keys():
                if records[version]["record_sha256"] != part_records[version]["record_sha256"]:
                    raise IntegrityError("Inconsistent shared ancestor")
            records.update(part_records)
            states.update(part_states)
            if len(records) > self.max_ancestry:
                raise IntegrityError("Combined ancestry size limit exceeded")
            architecture, roles = part_architecture, part_roles
        return records, states, architecture, roles

    def commit(self, parent, tensors, *, lineage_parents=(), metadata=None,
               source=None, journal_ref=None):
        """Branch from parent with a full candidate; never activate or add deltas."""
        full = state.snapshot(tensors)
        fields = self._user_fields(metadata, source, journal_ref)
        parents = [_version_id(parent)] + [_version_id(p) for p in lineage_parents]
        with flock(self._lock):
            records, states, architecture, roles = self._load_parents(parents)
            state.validate(full, architecture)
            return self._publish(
                full, states[parent], architecture, roles, [records[p] for p in parents],
                "replacement", fields,
            )

    def combine(self, parents, *, choices=None, base=None, metadata=None,
                source=None, journal_ref=None):
        """Three-way exact merge; choices maps conflicting keys to parent IDs.

        A unique lowest common DAG ancestor is the default base. Ambiguous
        merge bases require an explicit common ancestor, never a guessed one.
        """
        parents = [_version_id(p) for p in parents]
        if len(parents) < 2:
            raise ValueError("Combination requires at least two parents")
        fields = self._user_fields(metadata, source, journal_ref)
        with flock(self._lock):
            records, states, architecture, roles = self._load_parents(parents)
            common = set.intersection(*(_ancestors(records, p) for p in parents))
            if base is None:
                non_lowest = {
                    p["id"] for version in common for p in records[version]["parents"]
                }
                lowest = common - non_lowest
                if len(lowest) != 1:
                    raise ValueError("Ambiguous merge bases; specify base explicitly")
                base = next(iter(lowest))
            if _version_id(base) not in common:
                raise ValueError("Merge base must be a common ancestor")
            full, selection = _combined(parents, states, base, {} if choices is None else choices)
            return self._publish(
                full, states[parents[0]], architecture, roles, [records[p] for p in parents],
                "combine", fields, merge_base=base, selection=selection,
            )

    def resolve(self, version):
        with flock(self._lock, shared=True):
            _, states, _, _ = self._graph(version)
            return state.snapshot(states[version])

    def record(self, version):
        with flock(self._lock, shared=True):
            records, _, _, _ = self._graph(version)
            return decode_json(canonical_json(records[version]))

    def metadata(self, version):
        """Read one version record without resolving ancestor states."""
        with flock(self._lock, shared=True):
            return decode_json(canonical_json(self._read_record(version)))

    def changed_tensors(self, version):
        """Load only the exact replacement payload of one version."""
        with flock(self._lock, shared=True):
            record = self._read_record(version)
            return state.load_archive(
                self._file(version, "state.npz"), limits=self.archive_limits,
                expected_sha256=record["archive_sha256"])

    def activate(self, version):
        """Explicit activation also implements rollback to any verified version."""
        with flock(self._lock):
            records, _, _, _ = self._graph(version)
            atomic_json(self.root / "active.json", {
                "schema": 1, "id": version, "record_sha256": records[version]["record_sha256"],
            })

    @property
    def active(self):
        with flock(self._lock, shared=True):
            path = self.root / "active.json"
            if path.is_symlink():
                raise IntegrityError("Active pointer cannot be a symlink")
            if not path.exists():
                return None
            pointer = read_json(path)
            if (
                type(pointer) is not dict or set(pointer) != {"schema", "id", "record_sha256"}
                or type(pointer["schema"]) is not int or pointer["schema"] != 1
                or not is_sha256(pointer["record_sha256"])
            ):
                raise IntegrityError("Invalid active pointer")
            try:
                _version_id(pointer["id"])
            except ValueError as exc:
                raise IntegrityError("Invalid active version identifier") from exc
            records, _, _, _ = self._graph(pointer["id"])
            if records[pointer["id"]]["record_sha256"] != pointer["record_sha256"]:
                raise IntegrityError("Active record hash mismatch")
            return pointer["id"]
