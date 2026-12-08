"""Shared offline fakes. No network, no real model and no synthetic claim."""

from pathlib import Path
import torch

from kernel.registry import Registry


class FakeAdapter:
    name = "fake"

    def __init__(self, root):
        self.root = Path(root)
        self.registry_root = self.root / "registry"
        self._registry = Registry(self.registry_root)
        self._state = {
            "param:layer.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
            "param:layer.bias": torch.zeros(4),
            "buffer:running": torch.ones(2),
        }
        self.images = [self.root / "images" / "one.jpg"]
        self.images[0].parent.mkdir(parents=True, exist_ok=True)
        self.images[0].write_bytes(b"offline-fake-image")

    def ensure_baseline(self):
        try:
            return self._registry.record("W000")["id"]
        except Exception:
            return self._registry.initialize(
                self._state, parameter_keys=["param:layer.weight", "param:layer.bias"],
                buffer_keys=["buffer:running"], metadata={"adapter": "fake"},
            )

    def registry(self):
        return self._registry

    def inspect(self):
        entries = [{"name": name, "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype).replace("torch.", ""),
                    "elements": tensor.numel(), "bytes": tensor.numel() * 4,
                    "inference_relevant": True, "reason": "offline"} for name, tensor in sorted(self._state.items())]
        return {"adapter": "fake", "source": {"sha256": "0" * 64}, "end2end": True,
                "fused": False, "counts": {"parameters": 16, "buffers": 2,
                                           "parameter_tensors": 2, "buffer_tensors": 1},
                "head": {}, "input": {}, "architecture_sha256": "1" * 64,
                "state_sha256": "2" * 64, "modules": [], "state": entries}

    def read(self, version):
        return self._registry.resolve(version)

    def forward(self, state, images, *, capture=(), capture_inputs=(), interventions=None, fused=True):
        factor = 1.0
        if interventions:
            factor = float(next(iter(interventions.values()))["factor"])
        captures = {name: {"shape": [1], "mean": 0.0}
                    for name in list(capture) + list(capture_inputs)}
        return {"images": [{"path": str(images[0]), "input_shape": [1, 3, 32, 32],
                            "predictions": [[0, 0, 1, 1, 0.9 * factor, 0]],
                            "captures": captures}],
                "captures": captures}

    def export(self, state, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"offline-synthetic-checkpoint")
        return {"path": str(path)}

    def input_tensor(self, image_path):
        return torch.zeros(1, 3, 16, 16)

    def evaluate(self, path, *, limit=2, **kwargs):
        return {"weights_sha256": "3" * 64, "image_count": limit, "ground_truth": 2,
                "detections_sha256": "4" * 64,
                "metrics": {"fixed_confidence": {"precision_micro": 0.5, "recall_micro": 0.5,
                                                  "f1_micro": 0.5, "tp": 1, "fp": 1, "fn": 1},
                            "map50": 0.25}}


class ScriptedBackend:
    """Deterministic tool decisions for wiring tests; explicitly not Astra."""

    mode = "mock"

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = 0

    def invoke(self, request):
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        return {"result": step, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "metadata": {"mode": "mock", "upstream_verified": False,
                             "reported_models": [], "effort_verification": "not_verified"}}
