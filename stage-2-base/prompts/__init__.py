"""Versioned prompt files. Hash what was actually used in each session."""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
_PLACEHOLDER = re.compile(r"\{\{([a-zA-Z0-9_]+)\}\}")


def load(name, **values):
    path = ROOT / (name + ".md")
    text = path.read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    missing = sorted(set(_PLACEHOLDER.findall(text)))
    if missing:
        raise ValueError(f"Unrendered prompt placeholders: {missing}")
    from kernel.common import sha256
    return {"text": text, "sha256": sha256(text.encode("utf-8")),
            "path": str(path), "name": name}
