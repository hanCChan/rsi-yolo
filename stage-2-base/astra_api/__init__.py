"""Host-side company-model API. This package never executes research code."""

from .client import AstraClient
from .errors import APIError

__all__ = ["AstraClient", "APIError"]
