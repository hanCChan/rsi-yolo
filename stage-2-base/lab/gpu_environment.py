"""Repair only a detected cuDNN loader conflict, before starting research."""
import os
import sys


def ensure_compatible_cudnn():
    import torch
    try:
        torch.backends.cudnn.version()
    except RuntimeError as error:
        if "cuDNN version incompatibility" not in str(error):
            raise
        if os.environ.get("RSI_CUDNN_LOADER_REPAIRED"):
            raise
        env = dict(os.environ)
        env.pop("LD_LIBRARY_PATH", None)
        env.pop("LD_PRELOAD", None)
        env["RSI_CUDNN_LOADER_REPAIRED"] = "1"
        print("Detected incompatible external cuDNN; restarting research with bundled GPU libraries.",
              file=sys.stderr, flush=True)
        os.execvpe(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)
