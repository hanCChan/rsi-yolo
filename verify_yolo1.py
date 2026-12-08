"""Check the local YOLO inference environment without processing the dataset."""

import os
import ssl
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_ROOT = ROOT / "yolo1"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ENV_ROOT / ".yolo-config"))
os.environ.setdefault("MPLCONFIGDIR", str(ENV_ROOT / ".matplotlib"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
import torch
import torchvision
import ultralytics
from ultralytics import YOLO


def main():
    assert Path(sys.prefix).resolve() == ENV_ROOT, "Wrong Python environment"
    for module in (cv2, np, torch, torchvision, ultralytics):
        module_path = Path(module.__file__).resolve()
        assert module_path.is_relative_to(ENV_ROOT), (
            f"{module.__name__} is imported outside yolo1: {module_path}"
        )
    print(f"Python: {sys.version.split()[0]}")
    print(f"Interpreter: {sys.executable}")
    print(f"SSL: {ssl.OPENSSL_VERSION}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Torchvision: {torchvision.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"PyTorch CUDA runtime: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Visible GPU count: {torch.cuda.device_count()}")
        print(f"GPU 0: {torch.cuda.get_device_name(0)}")

    boxes = torch.tensor([[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 1.0, 1.0]])
    scores = torch.tensor([0.9, 0.5])
    keep = torchvision.ops.nms(boxes, scores, 0.5)
    assert keep.tolist() == [0, 1], "Torchvision CPU NMS failed"
    print("Torchvision CPU NMS: OK")

    weights = ROOT / "checkpoint" / "last.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights}")

    torch.set_num_threads(2)
    model = YOLO(str(weights))
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    results = model.predict(
        source=image,
        imgsz=96,
        device="cpu",
        save=False,
        verbose=False,
    )
    assert len(results) == 1, "Expected a result for the single test image"
    print(f"Model loaded: {weights}")
    print(f"CPU inference: OK ({len(results[0].boxes)} detections)")


if __name__ == "__main__":
    main()
