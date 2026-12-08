"""Model-agnostic research interface. YOLO26 is only the first implementation."""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ModelAdapter(Protocol):
    """Host-side operations a research subject may request on a model family."""

    name: str

    def inspect(self) -> dict:
        """Return architecture, tensor inventory and the actual inference path."""

    def state(self) -> dict[str, Any]:
        """Return every parameter and buffer as exact CPU tensors."""

    def roles(self) -> tuple[list[str], list[str]]:
        """Return (parameter keys, buffer keys), disjoint and complete."""

    def read(self, version: str) -> dict[str, Any]:
        """Resolve one registered version to exact CPU tensors."""

    def forward(self, tensors, images, *, capture=(), interventions=None) -> dict:
        """Run real inference on a copy; never mutate the registered state."""

    def export(self, tensors, path, *, verify=True) -> dict:
        """Write an independently loadable native checkpoint without precision loss."""

    def evaluate(self, weights_path, *, limit=None, manifest=None) -> dict:
        """Run the frozen Stage-1-compatible evaluator on a real checkpoint."""
