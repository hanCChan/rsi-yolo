"""Model-family adapters. The host calls these; research code never imports them."""

from .yolo26 import Yolo26Adapter

__all__ = ["Yolo26Adapter"]
