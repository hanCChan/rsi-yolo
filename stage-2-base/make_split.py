#!/usr/bin/env python
"""Create a grouped split proposal. Freezing requires --freeze and --operator."""

import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from lab import splits  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"))
    parser.add_argument("--images", default=None)
    parser.add_argument("--out", default=str(ROOT / "splits" / "proposal.json"))
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--operator", default=None)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    split_config = config["splits"]
    images_dir = Path(args.images or config["images"])
    if not images_dir.is_absolute():
        images_dir = (ROOT / images_dir).resolve()
    names = sorted(path.name for path in images_dir.iterdir()
                   if path.suffix.lower() in IMAGE_EXTS)
    proposal = splits.propose(
        names, seed=split_config["seed"], ratios=split_config["ratios"],
        group_by=split_config.get("group_by", "filename_prefix_before_ra"),
    )
    splits.verify(proposal)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(proposal, ensure_ascii=False, indent=1), encoding="utf-8")
    result = {"proposal": str(output), "images": proposal["images"],
              "groups": proposal["groups"], "sha256": proposal["sha256"]}
    if args.freeze:
        frozen = splits.freeze(proposal, operator=args.operator)
        frozen_path = output.with_name("frozen.json")
        frozen_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=1),
                               encoding="utf-8")
        result["frozen"] = str(frozen_path)
        result["operator"] = frozen["operator"]
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
