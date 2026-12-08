"""Rendering tests are interface checks, not causal/semantic feature evidence."""
import json
from pathlib import Path
import numpy as np
import cv2
import pytest
from lab.feature_views import paired_feature_view


def test_paired_shared_scale_and_scope(tmp_path):
    image = tmp_path / "one.jpg"
    cv2.imwrite(str(image), np.zeros((16, 24, 3), np.uint8))
    records = []
    for index, value in enumerate((1., 2.)):
        root = tmp_path / str(index)
        root.mkdir()
        np.save(root / "a.npy", np.full((1, 2, 4, 6), value, np.float32))
        records.append({"capture_id": f"c{index}", "version": f"W00{index}",
                        "mode": "raw", "state_sha256": str(index),
                        "root": str(root), "files": [{
                            "image": image.name, "module_slot": "model.19",
                            "name": "a.npy", "input_shape": [1, 3, 16, 24],
                            "shape": [1, 2, 4, 6], "source_image_sha256": "same",
                            "sha256": "activation"}]})
    class Store:
        def select(self, ids):
            return records
    pixels, report = paired_feature_view(
        Store(), ["c0", "c1"], image,
        {"case_id": "one:gt", "gt_box": [1, 1, 8, 8]}, ["model.19"], tmp_path / "view")
    assert pixels.shape == (400, 320, 3)
    assert report["inference_calls"] == 0
    assert [r["energy_mean"] for r in report["panels"]] == [1., 2.]
    assert all(r["color_scale"] == [0., 2.] for r in report["panels"])
    assert Path(report["view_file"]).is_file()
    records[1]["files"][0]["source_image_sha256"] = "other"
    with pytest.raises(ValueError, match="same mode/shape/input/source"):
        paired_feature_view(Store(), ["c0", "c1"], image, {"case_id": "x"},
                            ["model.19"], tmp_path / "bad")
