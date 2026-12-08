"""Deterministic grouped split proposal; freezing is an explicit operator action."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time


def group_key(name):
    # Match the project contract: filename prefix before the "ra" segment.
    prefix = Path(name).name.partition("ra")[0]
    return prefix or Path(name).stem


def _bucket(seed, group):
    digest = hashlib.sha256(f"{seed}|{group}".encode("utf-8")).hexdigest()
    return int(digest, 16) / float(1 << 256)


def propose(names, *, seed, ratios, group_by="filename_prefix_before_ra"):
    names = [Path(name).name for name in names]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate image names")
    for key in ("research", "development", "holdout"):
        if key not in ratios or ratios[key] <= 0:
            raise ValueError(f"Missing or non-positive ratio: {key}")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1")
    groups = defaultdict(list)
    for name in names:
        groups[group_key(name)].append(name)
    ordered = sorted(groups, key=lambda key: (_bucket(seed, key), key))
    total = len(ordered)
    research_end = max(1, round(total * ratios["research"]))
    development_end = max(research_end + 1,
                          round(total * (ratios["research"] + ratios["development"])))
    development_end = min(development_end, total - 1) if total > 2 else total
    assignment = {
        "research": ordered[:research_end],
        "development": ordered[research_end:development_end],
        "holdout": ordered[development_end:],
    }
    splits = {key: sorted(name for group in groups_list for name in groups[group])
              for key, groups_list in assignment.items()}
    if any(not splits[key] for key in splits):
        raise ValueError("Ratios produced an empty split; adjust ratios or grouping")
    hashes = {key: hashlib.sha256(
        ("\n".join(splits[key]) + "\n").encode("utf-8")).hexdigest() for key in splits}
    proposal = {
        "schema_version": 1, "seed": seed, "group_by": group_by,
        "ratios": ratios, "images": len(names), "groups": len(ordered),
        "splits": splits, "group_assignment": {key: sorted(value)
                                               for key, value in assignment.items()},
        "sha256": hashes,
        "note": "Proposal only. Freeze with an explicit operator action before formal use.",
    }
    proposal["proposal_sha256"] = hashlib.sha256(
        json.dumps({key: proposal[key] for key in proposal if key != "proposal_sha256"},
                   ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return proposal


def freeze(proposal, *, operator):
    if not isinstance(operator, str) or not operator.strip():
        raise ValueError("An explicit operator name is required to freeze a split")
    if proposal.get("ratios", {}).get("holdout", 0) <= 0:
        raise ValueError("A frozen split needs a positive holdout")
    frozen = {
        "schema_version": 1, "proposal_sha256": proposal["proposal_sha256"],
        "operator": operator.strip(), "frozen_at": time.time(),
        "splits": proposal["splits"], "sha256": proposal["sha256"],
        "note": "Frozen by an operator. Do not use the holdout for candidate selection.",
    }
    frozen["freeze_sha256"] = hashlib.sha256(
        json.dumps({key: frozen[key] for key in frozen if key != "freeze_sha256"},
                   ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return frozen


def verify(proposal):
    body = {key: proposal[key] for key in proposal if key != "proposal_sha256"}
    expected = hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")).hexdigest()
    if proposal.get("proposal_sha256") != expected:
        raise ValueError("Split proposal hash mismatch")
    seen = set()
    for key in ("research", "development", "holdout"):
        if key not in proposal["splits"]:
            raise ValueError(f"Missing split: {key}")
        for name in proposal["splits"][key]:
            if name in seen:
                raise ValueError("A split contains a duplicate image")
            seen.add(name)
    groups = {}
    for key, values in proposal["group_assignment"].items():
        for group in values:
            if group in groups:
                raise ValueError("A group appears in more than one split")
            groups[group] = key
    for key, names in proposal["splits"].items():
        for name in names:
            if groups.get(group_key(name)) != key:
                raise ValueError("A group crosses split boundaries")
    return True
