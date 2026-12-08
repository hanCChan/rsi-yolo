#!/usr/bin/env python
"""One bounded image-transport check using an authorized development image.

No model-weight inference, editing algorithm, or scientific analysis is run.
The original API ledger is reused, never reset. Requires explicit --live.
"""

import argparse
import base64
import json
from pathlib import Path
import sys
import secrets

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if not args.live:
        parser.error("--live is required; consumes one real Astra call")
    import cv2
    from astra_api import AstraClient
    from astra_api.config import load_settings
    from kernel.common import atomic_json, read_json, sha256_file

    split = read_json(ROOT / "splits" / "proposal.json")["splits"]
    name = split["development"][0]
    if name in split["holdout"] or name in split["research"]:
        raise ValueError("Development image overlaps an excluded split")
    path = ROOT.parent / "datasets" / "images" / "val_coco_part_4" / name
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("Development image could not be decoded")
    height, width = image.shape[:2]
    ratio = min(1.0, 512 / max(height, width))
    image = cv2.resize(image, (round(width * ratio), round(height * ratio)))
    success, jpeg = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
    if not success:
        raise ValueError("Development image could not be encoded")
    payload = {"ok": True, "observation": {"image": name, "native_images": [{
        "caption": "Authorized development photograph; verify image transport only.",
        "media_type": "image/jpeg", "data": base64.b64encode(jpeg.tobytes()).decode(),
    }]}}
    messages = [
        {"role": "system", "content": "Verify whether the actual attached image is visible. "
         "Reply in Chinese in one short sentence about visible image contents. This is an "
         "image-transport check only, not a detection-model research experiment."},
        {"role": "user", "content": "Use the supplied real image to verify native image transport."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "image_probe", "type": "function", "function": {
                "name": "view_case_image", "arguments": '{"case_id":"transport-only"}'}}]},
        {"role": "tool", "tool_call_id": "image_probe",
         "content": json.dumps(payload, ensure_ascii=False)},
    ]
    client = AstraClient(load_settings(ROOT / "configs" / "api_rsi.yaml"))
    before = client.store.snapshot()
    response = client.chat(messages, request_id="vision-probe-" + secrets.token_hex(6))
    result = {"image": name, "source_sha256": sha256_file(path),
              "response": response, "budget_before": before,
              "budget_after": client.store.snapshot(),
              "note": "Native image transport probe, not a weight-research result."}
    output = ROOT / "diagnostics" / "traffic-vision-probe.json"
    atomic_json(output, result)
    print(json.dumps({
        "native_image_count": response["rsi"].get("native_image_count"),
        "reported_model": response["rsi"].get("reported_models"),
        "answer": response["choices"][0]["message"]["content"],
        "report": str(output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
