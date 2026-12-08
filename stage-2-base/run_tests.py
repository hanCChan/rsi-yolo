#!/usr/bin/env python3
"""Offline tests; use yolo1 Python with -I -B for a reproducible import path."""

import argparse
from pathlib import Path
import sys
import tempfile
import unittest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", default="test_*.py")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    # Runtime test artifacts stay inside the user's writable workspace.
    tempfile.tempdir = str(root / ".runtime" / "tests")
    Path(tempfile.tempdir).mkdir(parents=True, exist_ok=True, mode=0o700)
    sys.path.insert(0, str(root))
    suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern=args.pattern)
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
