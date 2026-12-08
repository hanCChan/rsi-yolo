"""Full-development error atlas built from the frozen Stage-1 business cases.

No inference and no API calls: every row is derived from the existing
``cases.jsonl`` (business thresholds, IoU 0.3, confidence-first one-to-one
matching) and must sum back to the Stage-1 business TP/FP/FN, overall and per
class.  The low-confidence cache is post-TopK, so anything that would need the
internal candidate pool is labelled E08 instead of being guessed.
"""

import argparse
import collections
import hashlib
import json
import math
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE1 = ROOT.parent / "stage-1" / "business-traffic-w000-gpubound"
ATLAS = ROOT.parent / "stage-1" / "error-atlas"
SCHEMA_VERSION = 1

ATLAS_TYPES = {
    "E01": "正确类别置信度不足",
    "E02": "类别混淆",
    "E03": "定位不准确",
    "E04": "候选竞争或过滤",
    "E05": "重复检测",
    "E06": "背景误检",
    "E07": "严重特征缺失",
    "E08": "现有缓存无法确定",
}

# Stage-1 primary labels -> (atlas type, extra tags).  E07 is never assigned
# from the post-TopK cache: absence there does not prove missing features.
STAGE1_MAP = {
    "low_confidence_fn": ("E01", ()),
    "class_confusion_fn": ("E02", ()),
    "wrong_class_returned_candidate_fn": ("E02", ("below_threshold_wrong_class",)),
    "localization_fn": ("E03", ()),
    "occupied_candidate_fn": ("E04", ("candidate_owned_by_other_gt",)),
    "no_returned_candidate_fn": ("E08", ("possible_E04", "possible_E07", "needs_internal_forward")),
    "class_confusion_fp": ("E02", ()),
    "localization_fp": ("E03", ()),
    "duplicate_fp": ("E05", ("same_class",)),
    "overlap_fp": ("E05", ("cross_class_on_counted_object",)),
    "background_fp": ("E06", ()),
}
GAP_EDGES = (0.05, 0.1, 0.2, 0.3, 0.5)
SIZE_EDGES = (16, 32, 64, 128)  # sqrt(area) in original-image pixels


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _bucket(value, edges, labels):
    for edge, label in zip(edges, labels):
        if value < edge:
            return label
    return labels[-1]


def gap_bucket(gap):
    return _bucket(gap, GAP_EDGES, ("<0.05", "0.05-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.5", ">=0.5"))


def size_bucket(box):
    if not box:
        return None
    side = math.sqrt(max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0))
    return _bucket(side, SIZE_EDGES, ("<16", "16-32", "32-64", "64-128", ">=128"))


def _candidate(value):
    if not value:
        return None
    return {key: value.get(key) for key in
            ("class_id", "confidence", "threshold", "iou", "box", "raw_pred_index",
             "meets_matching_iou", "counterfactual_owner_gt_index")}


def atlas_row(case):
    """One business event -> one atlas row with exactly one primary type."""
    kind_of = case["metric_contribution"]
    kind = next(key for key in ("tp", "fn", "fp") if kind_of.get(key))
    stage1 = case["error_type"]
    base = {
        "case_id": case["case_id"], "kind": kind, "stage1_type": stage1,
        "image": case["image"], "gt_index": case.get("gt_index"),
        "gt_class": case.get("gt_class"), "gt_box": case.get("gt_box"),
        "pred_index": case.get("pred_index"), "pred_class": case.get("pred_class"),
        "pred_box": case.get("pred_box"), "confidence": case.get("confidence"),
        "threshold": case.get("threshold"), "iou": case.get("iou"),
    }
    if kind == "tp":
        base.update(atlas_type=None, tags=[], class_id=case["gt_class"],
                    size_bucket=size_bucket(case.get("gt_box")),
                    margin=(case["confidence"] - case["threshold"]))
        return base
    atlas_type, tags = STAGE1_MAP.get(stage1, ("E08", ("unmapped_stage1_type",)))
    tags = list(tags)
    best, gap = None, None
    if kind == "fn":
        best = _candidate(case.get("counterfactual_low_candidate")
                          or case.get("nearest_correct_class_raw_candidate"))
        if best and best["confidence"] is not None and best["threshold"] is not None:
            gap = best["threshold"] - best["confidence"]
        if atlas_type == "E01" and gap is not None:
            tags.append("gap" + gap_bucket(gap))
        nearest = _candidate(case.get("nearest_raw_candidate"))
        if nearest and nearest["class_id"] != case["gt_class"] and atlas_type != "E02":
            tags.append(f"nearest_other_class_{nearest['class_id']}")
        owner, box = case["gt_class"], case.get("gt_box")
    else:
        if case.get("overlap_gt_class") is not None:
            tags.append(f"overlap_gt_class_{case['overlap_gt_class']}")
        owner, box = case["pred_class"], case.get("pred_box")
    base.update(atlas_type=atlas_type, tags=tags, class_id=owner, best_candidate=best,
                confidence_gap=gap, capture_required=atlas_type == "E08",
                size_bucket=size_bucket(box), confusion_pair_id=case.get("confusion_pair_id"),
                overlap_gt_class=case.get("overlap_gt_class"))
    return base


def _quantiles(values):
    if not values:
        return None
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))]
    return {"count": len(values), "min": values[0], "p10": pick(0.1), "p50": pick(0.5),
            "p90": pick(0.9), "max": values[-1]}


def build(stage1=STAGE1, output=ATLAS):
    stage1, output = Path(stage1), Path(output)
    cases_path, report_path = stage1 / "cases.jsonl", stage1 / "report.json"
    profile = json.loads((stage1 / "profile.json").read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    aggregate = report["aggregate"]
    names = {int(key): value for key, value in profile["names"].items()}
    thresholds = {int(key): value for key, value in profile["thresholds"].items()}

    rows = []
    with cases_path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(atlas_row(json.loads(line)))
    ids = [row["case_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Stage-1 case_id values are not unique")

    totals = collections.Counter(row["kind"] for row in rows)
    expected = {key: aggregate[key] for key in ("tp", "fp", "fn")}
    if {key: totals[key] for key in expected} != expected:
        raise ValueError(f"Atlas totals {dict(totals)} differ from business evaluator {expected}")

    per_class = {}
    for item in aggregate["per_class"]:
        cid = item["class_id"]
        per_class[cid] = {
            "class_id": cid, "name": names.get(cid), "threshold": thresholds.get(cid),
            "business_included": item["business_included"],
            # class19 has no business threshold: counts stay 0, never imputed.
            "gt": item["instances"], "tp": item["tp"] or 0, "fp": item["fp"] or 0,
            "fn": item["fn"] or 0,
            "precision": item["precision"], "recall": item["recall"], "f1": item["f1"],
            "fn_types": collections.Counter(), "fp_types": collections.Counter(),
            "confused_as": collections.Counter(), "confused_from": collections.Counter(),
            "e01_gaps": [], "fp_confidence": [], "tp_margin": [],
            "fn_size": collections.Counter(), "tp_size": collections.Counter(),
        }
    observed = collections.defaultdict(collections.Counter)
    for row in rows:
        stats = per_class[row["class_id"]]
        observed[row["class_id"]][row["kind"]] += 1
        if row["kind"] == "tp":
            stats["tp_margin"].append(row["margin"])
            stats["tp_size"][row["size_bucket"]] += 1
        elif row["kind"] == "fn":
            stats["fn_types"][row["atlas_type"]] += 1
            stats["fn_size"][row["size_bucket"]] += 1
            if row["atlas_type"] == "E01" and row["confidence_gap"] is not None:
                stats["e01_gaps"].append(row["confidence_gap"])
        else:
            stats["fp_types"][row["atlas_type"]] += 1
            stats["fp_confidence"].append(row["confidence"])
    for cid, stats in per_class.items():
        got = {key: observed[cid][key] for key in ("tp", "fp", "fn")}
        if got != {key: stats[key] for key in ("tp", "fp", "fn")}:
            raise ValueError(f"class {cid}: atlas {got} differs from business per_class")
    # Class confusion comes from the evaluator's own one-to-one pairs.
    pairs = collections.defaultdict(dict)
    for row in rows:
        if row["stage1_type"] in {"class_confusion_fn", "class_confusion_fp"}:
            pairs[row["confusion_pair_id"]][row["kind"]] = row
    for pair in pairs.values():
        if "fn" in pair and "fp" in pair:
            gt, pred = pair["fn"]["gt_class"], pair["fp"]["pred_class"]
            per_class[gt]["confused_as"][pred] += 1
            per_class[pred]["confused_from"][gt] += 1

    class_stats = []
    for cid in sorted(per_class):
        stats = per_class[cid]
        e01 = stats.pop("e01_gaps")
        class_stats.append({
            **{key: stats[key] for key in ("class_id", "name", "threshold", "business_included",
                                           "gt", "tp", "fp", "fn", "precision", "recall", "f1")},
            "fn_types": dict(stats["fn_types"]), "fp_types": dict(stats["fp_types"]),
            "top_confused_as": stats["confused_as"].most_common(5),
            "top_confused_from": stats["confused_from"].most_common(5),
            "e01_gap": _quantiles(e01),
            "e01_gap_buckets": dict(collections.Counter(gap_bucket(gap) for gap in e01)),
            "fp_confidence": _quantiles(stats["fp_confidence"]),
            "tp_margin": _quantiles(stats["tp_margin"]),
            "fn_size": dict(stats["fn_size"]), "tp_size": dict(stats["tp_size"]),
        })

    groups = collections.defaultdict(list)
    for row in rows:
        if row["kind"] != "tp":
            groups[(row["kind"], row["atlas_type"], row["class_id"])].append(row)
    error_groups = []
    for (kind, atlas_type, cid), members in groups.items():
        ordered = sorted(members, key=lambda row: (row["confidence_gap"] is None,
                                                   row["confidence_gap"] or 0.0, row["case_id"]))
        error_groups.append({
            "group_id": f"{kind}:{atlas_type}:c{cid}", "kind": kind, "atlas_type": atlas_type,
            "atlas_type_zh": ATLAS_TYPES[atlas_type], "class_id": cid, "class_name": names.get(cid),
            "count": len(members), "images": len({row["image"] for row in members}),
            "gap": _quantiles([row["confidence_gap"] for row in members
                               if row["confidence_gap"] is not None]),
            "example_case_ids": [row["case_id"] for row in ordered[:10]],
        })
    error_groups.sort(key=lambda group: (-group["count"], group["group_id"]))

    type_totals = collections.Counter((row["kind"], row["atlas_type"]) for row in rows
                                      if row["kind"] != "tp")
    e01 = [row["confidence_gap"] for row in rows
           if row["atlas_type"] == "E01" and row["confidence_gap"] is not None]
    precision = expected["tp"] / (expected["tp"] + expected["fp"]) if expected["tp"] + expected["fp"] else 0.0
    recall = expected["tp"] / (expected["tp"] + expected["fn"]) if expected["tp"] + expected["fn"] else 0.0
    summary = {
        "schema_version": SCHEMA_VERSION, "version": report.get("version", "W000"),
        "population": report.get("population"), "images": aggregate["image_count"],
        "metric_scope": aggregate["metric_scope"], "matching": aggregate["matching"],
        "matching_iou": aggregate["matching_iou"],
        "source": {"cases_sha256": sha256_file(cases_path),
                   "report_sha256": sha256_file(report_path),
                   "profile_sha256": sha256_file(stage1 / "profile.json")},
        **expected, "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "atlas_types": ATLAS_TYPES,
        "fn_by_type": {t: type_totals[("fn", t)] for t in ATLAS_TYPES if type_totals[("fn", t)]},
        "fp_by_type": {t: type_totals[("fp", t)] for t in ATLAS_TYPES if type_totals[("fp", t)]},
        "stage1_types": dict(collections.Counter(row["stage1_type"] for row in rows)),
        "e01_gap": _quantiles(e01),
        "e01_gap_buckets": dict(collections.Counter(gap_bucket(gap) for gap in e01)),
        "top_error_groups": [{key: group[key] for key in
                              ("group_id", "atlas_type_zh", "class_name", "count")}
                             for group in error_groups[:15]],
        # Arithmetic only, not a prediction.
        "targets": {"recall_plus_1pp_net_tp": math.ceil(0.01 * (expected["tp"] + expected["fn"])),
                    "precision_floor": precision},
        "notes": [
            "每个业务FN/FP只有一个主类型；附加信息放在tags，不重复计数。",
            "E01仅表示返回缓存中有未占用的正确类低分框；不代表只需提高分类分数即可修复。",
            "E08为返回缓存(post-TopK, conf>=0.001, max_det=300)不能判断的漏检，需要针对性内部forward；未据此推断E07。",
            "尺寸按原图像素sqrt(area)分桶；缓存没有尺度/anchor身份。",
            "confusion.json来自Stage-1评价器的独立class-agnostic矩阵，与class-aware指标口径不同。",
        ],
    }

    output.mkdir(parents=True, exist_ok=True)
    temporary = output / ".building"
    temporary.mkdir(exist_ok=True)

    def dump(name, value):
        (temporary / name).write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")

    dump("class_stats.json", class_stats)
    dump("confusion.json", {**aggregate["confusion"], "names": names})
    dump("error_groups.json", error_groups)
    for kind in ("fn", "fp", "tp"):
        with (temporary / f"{kind}_cases.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                if row["kind"] == kind:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    database = temporary / "case_index.sqlite3"
    database.unlink(missing_ok=True)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE cases (case_id TEXT PRIMARY KEY, kind TEXT, atlas_type TEXT, "
            "stage1_type TEXT, class_id INTEGER, gt_class INTEGER, pred_class INTEGER, "
            "image TEXT, confidence REAL, confidence_gap REAL, iou REAL, size_bucket TEXT, "
            "capture_required INTEGER, tags TEXT, record TEXT)")
        connection.executemany(
            "INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(row["case_id"], row["kind"], row["atlas_type"], row["stage1_type"],
              row["class_id"], row["gt_class"], row["pred_class"], row["image"],
              row["confidence"], row.get("confidence_gap"), row["iou"], row["size_bucket"],
              int(bool(row.get("capture_required"))), ",".join(row["tags"]),
              json.dumps(row, ensure_ascii=False)) for row in rows])
        for column in ("kind", "atlas_type", "class_id", "image", "confidence_gap"):
            connection.execute(f"CREATE INDEX idx_{column} ON cases({column})")
    dump("summary.json", summary)  # written last: marks a complete build
    for path in temporary.iterdir():
        path.replace(output / path.name)
    temporary.rmdir()
    return summary


class ErrorAtlas:
    """Read-only query interface over a built atlas."""

    ORDER = {"gap": "confidence_gap IS NULL, confidence_gap, case_id",
             "confidence": "confidence DESC, case_id", "case_id": "case_id"}

    def __init__(self, directory=ATLAS):
        self.directory = Path(directory)
        self.summary = json.loads((self.directory / "summary.json").read_text(encoding="utf-8"))
        uri = (self.directory / "case_index.sqlite3").resolve().as_uri() + "?mode=ro"
        self._db = sqlite3.connect(uri, uri=True, check_same_thread=False)

    def class_stats(self):
        return json.loads((self.directory / "class_stats.json").read_text(encoding="utf-8"))

    def groups(self, *, kind=None, atlas_type=None, class_id=None, limit=30):
        rows = json.loads((self.directory / "error_groups.json").read_text(encoding="utf-8"))
        rows = [row for row in rows
                if (kind is None or row["kind"] == kind)
                and (atlas_type is None or row["atlas_type"] == atlas_type)
                and (class_id is None or row["class_id"] == class_id)]
        return rows[:limit]

    def query(self, *, kind=None, atlas_type=None, class_id=None, image=None, tag=None,
              max_gap=None, min_gap=None, order="gap", limit=50, offset=0):
        if order not in self.ORDER:
            raise ValueError(f"order must be one of {sorted(self.ORDER)}")
        clauses, params = [], []
        for column, value in (("kind", kind), ("atlas_type", atlas_type),
                              ("class_id", class_id), ("image", image)):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        if tag is not None:
            clauses.append("(',' || tags || ',') LIKE ?")
            params.append(f"%,{tag},%")
        if max_gap is not None:
            clauses.append("confidence_gap <= ?")
            params.append(float(max_gap))
        if min_gap is not None:
            clauses.append("confidence_gap >= ?")
            params.append(float(min_gap))
        where = " AND ".join(clauses) or "1=1"
        total = self._db.execute(f"SELECT COUNT(*) FROM cases WHERE {where}", params).fetchone()[0]
        limit, offset = max(1, min(int(limit), 500)), max(0, int(offset))
        records = self._db.execute(
            f"SELECT record FROM cases WHERE {where} ORDER BY {self.ORDER[order]} LIMIT ? OFFSET ?",
            params + [limit, offset]).fetchall()
        return {"total": total, "offset": offset,
                "cases": [json.loads(record) for (record,) in records]}

    def case(self, case_id):
        row = self._db.execute("SELECT record FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if row is None:
            raise KeyError(case_id)
        return json.loads(row[0])

    def close(self):
        self._db.close()


def ensure(stage1=STAGE1, output=ATLAS):
    """Reuse the verified cache, or rebuild from CPU records only."""
    import fcntl
    stage1, output = Path(stage1), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".atlas.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        source = {key + "_sha256": sha256_file(stage1 / filename)
                  for key, filename in (("cases", "cases.jsonl"),
                                        ("report", "report.json"),
                                        ("profile", "profile.json"))}
        required = ("summary.json", "class_stats.json", "confusion.json", "error_groups.json",
                    "fn_cases.jsonl", "fp_cases.jsonl", "tp_cases.jsonl", "case_index.sqlite3")
        candidate = None
        try:
            if all((output / name).is_file() for name in required):
                candidate = ErrorAtlas(output)
                counts = dict(candidate._db.execute("SELECT kind, COUNT(*) FROM cases GROUP BY kind"))
                summary = candidate.summary
                if (summary.get("schema_version") == SCHEMA_VERSION
                        and summary.get("source") == source
                        and all(counts.get(k, 0) == summary[k] for k in ("tp", "fp", "fn"))
                        and len(candidate.class_stats()) == 20):
                    return candidate
        except (OSError, ValueError, KeyError, sqlite3.Error):
            pass
        if candidate is not None:
            candidate.close()
        build(stage1, output)
        return ErrorAtlas(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, default=STAGE1)
    parser.add_argument("--output", type=Path, default=ATLAS)
    args = parser.parse_args()
    summary = build(args.stage1, args.output)
    print(json.dumps({key: summary[key] for key in
                      ("tp", "fp", "fn", "precision", "recall", "f1", "fn_by_type",
                       "fp_by_type", "e01_gap_buckets", "top_error_groups")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
