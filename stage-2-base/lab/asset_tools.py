"""Shared read/write asset tool factories, separated from retired multi-agent runners."""
import re
from astra_api import APIError

PREDICTION_DIRECTIONS = ["up", "down", "flat", "mixed", "unchanged", "fails",
                         "succeeds", "not_comparable", "invalid", "unknown"]
PREDICTION_SCHEMA = {
    "type": "array", "maxItems": 32,
    "items": {"type": "object", "properties": {
        "quantity": {"type": "string"},
        "direction": {"type": "string", "enum": PREDICTION_DIRECTIONS},
        "note": {"type": "string"},
        "tolerance": {"type": "number", "minimum": 0},
    }, "required": ["quantity", "direction"], "additionalProperties": False},
}
COUNTEREXAMPLE_SCHEMA = {"type": "array", "maxItems": 32,
                        "items": {"type": "string"}}


def knowledge_tools(bank, episodes, registry):
    def validate_refs(evidence):
        if not isinstance(evidence, list) or not evidence:
            raise APIError("invalid_evidence", "evidence must be a nonempty list")
        known = ("case", "image", "file", "prediction", "call", "tool", "job", "capture",
                 "program", "artifact", "version", "episode", "knowledge",
                 "observation", "data_program", "promotion", "selection", "handoff",
                 "dev-eval", "full-eval", "prediction_status", "independent",
                 "list_", "read_", "compare_", "trace_", "register_", "submit_",
                 "freeze_", "revise_", "host-")
        for item in evidence:
            if not isinstance(item, str) or not item.strip():
                raise APIError("invalid_evidence", "evidence entries must be nonempty strings")
            if len(item) > 600:
                raise APIError("invalid_evidence", "each evidence entry must be <=600 chars")
            if re.fullmatch(r"W[0-9]{3,}", item):
                registry.record(item)
            elif item.startswith("E-"):
                if episodes.get(item) is None:
                    raise APIError("invalid_evidence", f"Unknown episode: {item}")
            elif re.match(r"p-[0-9a-f]+(?:/.*)?$", item):
                continue
            elif re.fullmatch(r"c-[0-9a-f]{32}", item):
                continue
            elif item.startswith(known) or ":" in item or "=" in item:
                continue
            else:
                raise APIError(
                    "invalid_evidence",
                    f"Unsupported evidence reference: {item[:120]}. Use a real "
                    "version, episode, program/job/artifact id, case id, or tool call id.")
        return evidence

    def submit(arguments, *, call_id=None):
        try:
            evidence = validate_refs(arguments.get("evidence"))
            return bank.submit(
                kind=arguments["kind"], statement=arguments["statement"],
                conditions=arguments.get("conditions"), evidence=evidence,
                confidence=arguments.get("confidence"),
                author=arguments.get("author", "astra"),
                procedure=arguments.get("procedure"),
                predicts=arguments.get("predicts"),
                counterexamples=arguments.get("counterexamples"),
            )
        except APIError:
            raise
        except Exception as error:
            raise APIError("invalid_knowledge", str(error)) from None

    def revise(arguments, *, call_id=None):
        try:
            evidence = validate_refs(arguments.get("evidence"))
            return bank.revise(
                arguments["knowledge_id"], statement=arguments["statement"],
                evidence=evidence, conditions=arguments.get("conditions"),
                confidence=arguments.get("confidence"), kind=arguments.get("kind"),
                author=arguments.get("author", "astra"),
                procedure=arguments.get("procedure"),
                predicts=arguments.get("predicts"),
                counterexamples=arguments.get("counterexamples"),
            )
        except APIError:
            raise
        except Exception as error:
            raise APIError("invalid_knowledge", str(error)) from None

    def search(arguments, *, call_id=None):
        return {"entries": bank.search(arguments["query"],
                                       limit=min(int(arguments.get("limit", 20)), 100),
                                       module=arguments.get("module"))}

    def listing(arguments, *, call_id=None):
        return {"entries": bank.top(limit=min(int(arguments.get("limit", 20)), 100),
                                    kind=arguments.get("kind"))}

    return {
        "search_knowledge": {
            "description": "Search active MechanismBank entries by text.",
            "schema": {"type": "object", "properties": {
                "query": {"type": "string"},
                "module": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            }, "required": ["query"], "additionalProperties": False},
            "handler": search,
        },
        "submit_knowledge": {
            "description": ("Submit a versioned mechanism or tool-use knowledge entry with real "
                            "evidence references. Predictive entries must name a quantity, a "
                            "direction, applicability conditions and counterexamples."),
            "schema": {"type": "object", "properties": {
                "kind": {"type": "string", "enum": sorted(
                    ["mathematical", "experimental", "hypothesis", "tool_experience",
                     "cross_model"])},
                "statement": {"type": "string"},
                "conditions": {"type": "object"},
                "evidence": {"type": "array", "items": {"type": "string"}},
                "procedure": {"type": "object"},
                "predicts": PREDICTION_SCHEMA,
                "counterexamples": COUNTEREXAMPLE_SCHEMA,
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "author": {"type": "string"},
            }, "required": ["kind", "statement", "evidence"], "additionalProperties": False},
            "handler": submit,
        },
        "list_knowledge": {
            "description": "List active knowledge entries, highest confidence first.",
            "schema": {"type": "object", "properties": {
                "kind": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            }, "additionalProperties": False},
            "handler": listing,
        },
        "revise_knowledge": {
            "description": "Revise an existing knowledge entry; the old entry is superseded and evidence is revalidated.",
            "schema": {"type": "object", "properties": {
                "knowledge_id": {"type": "integer", "minimum": 1},
                "kind": {"type": "string", "enum": sorted(
                    ["mathematical", "experimental", "hypothesis", "tool_experience",
                     "cross_model"])},
                "statement": {"type": "string"},
                "conditions": {"type": "object"},
                "evidence": {"type": "array", "items": {"type": "string"}},
                "procedure": {"type": "object"},
                "predicts": PREDICTION_SCHEMA,
                "counterexamples": COUNTEREXAMPLE_SCHEMA,
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "author": {"type": "string"},
            }, "required": ["knowledge_id", "statement", "evidence"],
                "additionalProperties": False},
            "handler": revise,
        },
    }


def data_tools(context, sandbox, *, allow_register=True, author="Astra"):
    def listing(arguments, *, call_id=None):
        return {"programs": context.data_programs.list(
            limit=min(int(arguments.get("limit", 50)), 200))}

    def register(arguments, *, call_id=None):
        if not allow_register:
            raise APIError("permission", "Data-program registration is disabled here")
        job_id = arguments["job_id"]
        if (not isinstance(job_id, str) or not job_id.startswith("p-")
                or not all(char in "0123456789abcdef" for char in job_id[2:])):
            raise APIError("invalid_job", "job_id 格式无效")
        job_dir = (sandbox.root / "jobs" / job_id).resolve()
        if job_dir.parent != (sandbox.root / "jobs").resolve():
            raise APIError("unknown_job", "Unknown research job")
        try:
            return context.data_programs.register(
                job_dir=job_dir, name=arguments["name"],
                description=arguments.get("description"), author=author,
                parent_id=arguments.get("parent_id"),
                version_label=arguments.get("version"),
            )
        except Exception as error:
            raise APIError("invalid_data_program", str(error)) from None

    def read(arguments, *, call_id=None):
        value = context.data_programs.get(arguments["program_id"])
        if value is None:
            raise APIError("unknown_data_program", "Unknown data program")
        return value

    def artifact(arguments, *, call_id=None):
        try:
            path = context.data_programs.artifact_path(
                arguments["program_id"], arguments["file"], sandbox.root)
        except Exception as error:
            raise APIError("invalid_artifact", str(error)) from None
        offset = int(arguments.get("offset", 0))
        limit = min(int(arguments.get("limit", 120)), 400)
        if path.stat().st_size > 16 * 1024 * 1024:
            raise APIError("artifact_too_large", "Artifact is too large to page as text")
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return {"program_id": arguments["program_id"], "file": arguments["file"],
                "offset": offset, "total_lines": len(lines),
                "returned": len(lines[offset:offset + limit]),
                "lines": lines[offset:offset + limit]}

    tools = {
        "list_data_programs": {
            "description": "List versioned data programs with lineage, validation status and artifacts.",
            "schema": {"type": "object", "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            }, "additionalProperties": False},
            "handler": listing,
        },
        "read_data_program": {
            "description": "Read one data program's metadata, lineage and validation record.",
            "schema": {"type": "object", "properties": {
                "program_id": {"type": "integer", "minimum": 1},
            }, "required": ["program_id"], "additionalProperties": False},
            "handler": read,
        },
        "read_data_artifact": {
            "description": "Read a bounded text page of one real data-program artifact.",
            "schema": {"type": "object", "properties": {
                "program_id": {"type": "integer", "minimum": 1},
                "file": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 400},
            }, "required": ["program_id", "file"], "additionalProperties": False},
            "handler": artifact,
        },
        "register_data_program": {
            "description": "Register a real run_research_program job as a versioned data program. parent_id records evolution lineage.",
            "schema": {"type": "object", "properties": {
                "name": {"type": "string"}, "job_id": {"type": "string"},
                "description": {"type": "string"},
                "parent_id": {"type": "integer", "minimum": 1},
                "version": {"type": "string"},
            }, "required": ["name", "job_id"], "additionalProperties": False},
            "handler": register,
        },
    }
    return tools
