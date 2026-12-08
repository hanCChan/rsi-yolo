"""Experiment configuration loader; refuses silent defaults."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(path=None):
    path = Path(path or (ROOT / "configs" / "experiment.yaml"))
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("Invalid experiment configuration")
    for key in ("adapter", "source_weights", "source_sha256", "images", "labels",
                "stage1_evaluator", "inference", "selection", "splits", "runtime"):
        if key not in value:
            raise ValueError(f"Missing experiment field: {key}")
    runtime = value["runtime"]
    if runtime["device"] != "cpu":
        raise ValueError("This project currently runs research on CPU only")
    return value
