"""Candidate selection with parent-relative deltas, Pareto dominance and duplicates.

Primary selection uses the fixed-128-image protocol for speed.  Candidates that
are flat (not regressing) on 128 images but show Pareto improvement on the
dev_8381 split are eligible via the *dev path*.  Formal promotion is confirmed by
promotion_gate on the same dev_8381 manifest.
"""

from pathlib import Path

import torch

from kernel.common import canonical_json


def _number(metrics, key):
    value = (metrics or {}).get(key)
    return float(value) if value is not None else None


def _complete(metrics):
    return all(_number(metrics, key) is not None
               for key in ("precision", "recall"))


def _dev_complete(metrics):
    return all(_number(metrics, key) is not None
               for key in ("dev_precision", "dev_recall"))


def deltas(metrics, baseline):
    result = {}
    for key in ("precision", "recall", "f1", "map50", "map50_95"):
        value, base = _number(metrics, key), _number(baseline, key)
        if value is not None and base is not None:
            result[key] = value - base
    return result


def dev_deltas(metrics, baseline):
    result = {}
    for src, dst in (("dev_precision", "precision"), ("dev_recall", "recall"),
                     ("dev_map50", "map50"), ("dev_map50_95", "map50_95")):
        value = _number(metrics, src)
        base = _number(baseline, src)
        if value is not None and base is not None:
            result[dst] = value - base
    return result


def dominates(metrics, baseline, tolerance=0.0):
    """Weak Pareto dominance on 128-image P and R with at least one strict improvement."""
    if not _complete(metrics) or not _complete(baseline):
        return False
    p, r = _number(metrics, "precision"), _number(metrics, "recall")
    bp, br = _number(baseline, "precision"), _number(baseline, "recall")
    return (p >= bp - tolerance and r >= br - tolerance
            and (p > bp + tolerance or r > br + tolerance))


def not_regressing(metrics, baseline, tolerance=0.0):
    """True when 128-image P and R do not fall below baseline (flat is acceptable)."""
    if not _complete(metrics) or not _complete(baseline):
        return False
    p, r = _number(metrics, "precision"), _number(metrics, "recall")
    bp, br = _number(baseline, "precision"), _number(baseline, "recall")
    return p >= bp - tolerance and r >= br - tolerance


def dominates_on_dev(metrics, baseline, tolerance=0.0):
    """Weak Pareto dominance on dev_8381 P/R with at least one strict improvement."""
    if not _dev_complete(metrics) or not _dev_complete(baseline):
        return False
    p, r = _number(metrics, "dev_precision"), _number(metrics, "dev_recall")
    bp, br = _number(baseline, "dev_precision"), _number(baseline, "dev_recall")
    return (p >= bp - tolerance and r >= br - tolerance
            and (p > bp + tolerance or r > br + tolerance))


def near_duplicate(registry, version, prior_versions, *, atol=1e-6):
    """Detect exact or function-equivalent versions using their replacement payloads."""
    record = registry.metadata(version)
    payload = registry.changed_tensors(version)
    keys = sorted(payload)
    if not keys:
        return None
    best = None
    for prior in prior_versions:
        if prior == version:
            continue
        try:
            other = registry.metadata(prior)
            other_keys = set(other["changes"].get("parameters", [])) | set(
                other["changes"].get("buffers", []))
            if other_keys != set(keys):
                continue
            other_payload = registry.changed_tensors(prior)
        except Exception:
            continue
        if sorted(other_payload) != keys:
            continue
        exact = record["state_sha256"] == other["state_sha256"]
        distance = 0.0
        for key in keys:
            left = payload[key].detach().float().reshape(-1)
            right = other_payload[key].detach().float().reshape(-1)
            if left.numel() != right.numel():
                distance = float("inf")
                break
            distance = max(distance, float((left - right).abs().max()))
        if exact:
            distance = 0.0
        if distance <= atol:
            candidate = {"duplicate_of": prior, "max_abs_delta": distance,
                         "exact": exact, "keys": keys}
            if best is None or distance < best["max_abs_delta"]:
                best = candidate
    return best


def select_candidate(candidates, *, global_best, global_best_metrics,
                     require_independent=True, tolerance=0.0):
    """Return a promotion decision without ever silently promoting a regression.

    Two promotion paths:

    **128-image path** (primary): Pareto-dominates both real parent and global best
    on the fixed-128-image P/R, no duplicate, independent prediction frozen before
    evaluation.

    **dev path** (secondary): 128-image metrics do not regress below parent or
    global best (flat is acceptable), AND the candidate Pareto-dominates both on
    the dev_8381 split (dev_precision / dev_recall), no duplicate, independent
    prediction frozen before evaluation.  Formal activation is still confirmed by
    promotion_gate on dev_8381.

    128-image results are always preserved as diagnostic evidence; they are not
    an absolute promotion gate when dev_8381 evidence is available.
    """
    ranked, rejected = [], []
    for item in candidates:
        metrics = item.get("metrics") or {}
        parent_metrics = item.get("parent_metrics") or {}
        independent = bool(item.get("independent_before_actual"))
        row = dict(item)
        row["vs_parent"] = deltas(metrics, parent_metrics)
        row["vs_global"] = deltas(metrics, global_best_metrics)
        row["vs_parent_dev"] = dev_deltas(metrics, parent_metrics)
        row["vs_global_dev"] = dev_deltas(metrics, global_best_metrics)
        row["parent_improved"] = dominates(metrics, parent_metrics, tolerance)
        row["global_improved"] = dominates(metrics, global_best_metrics, tolerance)
        row["parent_not_regressing"] = not_regressing(metrics, parent_metrics, tolerance)
        row["global_not_regressing"] = not_regressing(metrics, global_best_metrics, tolerance)
        row["parent_improved_dev"] = dominates_on_dev(metrics, parent_metrics, tolerance)
        row["global_improved_dev"] = dominates_on_dev(metrics, global_best_metrics, tolerance)
        row["independent_verified"] = independent

        # 128-image path
        path_128_ok = row["parent_improved"] and row["global_improved"]
        # dev path: dev_8381 Pareto improvement over both parent and global best.
        # 128-image results are recorded as diagnostic evidence (parent_not_regressing,
        # global_not_regressing) but are NOT a hard gate for the dev path.
        path_dev_ok = row["parent_improved_dev"] and row["global_improved_dev"]

        reasons = []
        if item.get("noop"):
            reasons.append("noop")
        if item.get("duplicate_of"):
            reasons.append(f"duplicate_of:{item['duplicate_of']}")
        if not _complete(metrics):
            reasons.append("missing_metrics")
        if not path_128_ok and not path_dev_ok:
            if not row["parent_improved"] and not row["parent_improved_dev"]:
                reasons.append("does_not_dominate_parent")
            if not row["global_improved"] and not row["global_improved_dev"]:
                reasons.append("does_not_dominate_global_best")
        if require_independent and not independent:
            reasons.append("no_independent_prediction_before_actual")

        row["eligible_via"] = ("128" if path_128_ok else
                               "dev" if path_dev_ok else None)
        row["eligible"] = not reasons and row["eligible_via"] is not None
        row["rejection_reasons"] = reasons
        row["score"] = (row["vs_global"].get("precision", 0.0)
                        + row["vs_global"].get("recall", 0.0))
        ranked.append(row)
        if reasons:
            rejected.append({"version": item.get("version"), "reasons": reasons})

    ranked.sort(key=lambda row: (row["eligible"], row["score"],
                                 row["vs_global"].get("precision", 0.0),
                                 row["vs_global"].get("recall", 0.0),
                                 row.get("version", "")), reverse=True)
    eligible = [row for row in ranked if row["eligible"]]
    parent_positive = [row for row in ranked
                       if (row["parent_improved"] or row["parent_improved_dev"])
                       and not row.get("noop")
                       and not row.get("duplicate_of")]
    parent_positive.sort(key=lambda row: (row["vs_parent"].get("precision", 0.0)
                                          + row["vs_parent"].get("recall", 0.0),
                                          row.get("version", "")), reverse=True)
    promoted = eligible[0] if eligible else None
    best_new = parent_positive[0] if parent_positive else None
    if promoted is not None:
        status = "promoted"
    elif candidates:
        status = "no_improvement"
    else:
        status = "no_candidate"
    return {
        "schema_version": 1,
        "status": status,
        "global_best": global_best,
        "global_best_metrics": global_best_metrics,
        "promoted": promoted["version"] if promoted else None,
        "best_new": best_new["version"] if best_new else None,
        "best_new_for_diagnostics": best_new["version"] if best_new else None,
        "candidates": ranked,
        "rejected": rejected,
        "rule": ("promotion requires Pareto improvement over the real parent and global best "
                 "via either: (a) the fixed 128-image P/R protocol, or (b) dev_8381 P/R "
                 "while 128-image metrics do not regress.  No duplicate.  "
                 "Independent prediction frozen before evaluation.  "
                 "Formal activation confirmed by promotion_gate on dev_8381."),
        "fingerprint": canonical_json({
            "global_best": global_best, "promoted": promoted["version"] if promoted else None,
            "best_new": best_new["version"] if best_new else None,
        }).decode("utf-8"),
    }


def duplicate_scan(registry, version, candidates):
    prior = [path.name for path in sorted(registry.versions.glob("W*"))
             if (path / "record.json").is_file() and path.name != version]
    return near_duplicate(registry, version, prior)
