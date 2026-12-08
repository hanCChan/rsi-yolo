"""Durable host-controlled precharges. There is deliberately no refund API."""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from .common import IntegrityError, Journal, flock, safe_id


class BudgetExceeded(ValueError):
    """No counters were charged because one or more limits would be exceeded."""


def _counters(values):
    if not isinstance(values, Mapping):
        raise ValueError("Counters must be a mapping")
    result = {}
    for key, value in values.items():
        safe_id(key)
        if type(value) is not int or value < 0:
            raise ValueError("Budget counters must be non-negative integers")
        result[key] = value
    return result


class Budget:
    """Precharge before executing any operation; exceptions never refund.

    Each root is one budget. All users must use this host API, not write the
    journal directly. Reopening with different limits fails closed.
    """

    def __init__(self, root, limits):
        self.root = Path(root)
        self._limits = MappingProxyType(_counters(limits))
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = self.root / ".budget.lock"
        with flock(self._lock):
            self._journal = Journal(self.root / "budget.jsonl")
            entries = self._journal.verify()
            if not entries:
                self._journal.append({"kind": "limits", "limits": dict(self._limits)})
            self._spent(self._journal.verify())

    @property
    def limits(self):
        return self._limits

    def _spent(self, entries):
        expected = {"kind": "limits", "limits": dict(self._limits)}
        if not entries or entries[0]["event"] != expected:
            raise IntegrityError("Resume limits do not match the frozen host limits")
        # bool compares equal to int in Python; validate persisted types too.
        try:
            if _counters(entries[0]["event"]["limits"]) != dict(self._limits):
                raise IntegrityError("Invalid persisted limits")
        except ValueError as exc:
            raise IntegrityError("Invalid persisted limits") from exc
        used = dict.fromkeys(self._limits, 0)
        for entry in entries[1:]:
            event = entry["event"]
            if (
                set(event) != {"kind", "costs", "reason"} or event["kind"] != "charge"
                or (event["reason"] is not None and type(event["reason"]) is not str)
            ):
                raise IntegrityError("Invalid budget ledger event")
            try:
                costs = _counters(event["costs"])
            except ValueError as exc:
                raise IntegrityError("Invalid persisted precharge") from exc
            if set(costs) - set(used):
                raise IntegrityError("Unknown persisted budget dimension")
            for key, cost in costs.items():
                used[key] += cost
                if used[key] > self._limits[key]:
                    raise IntegrityError("Persisted budget exceeds host limits")
        return used

    def snapshot(self):
        with flock(self._lock, shared=True):
            used = self._spent(self._journal.verify())
            return {
                "limits": dict(self._limits),
                "used": used,
                "remaining": {key: self._limits[key] - used[key] for key in used},
            }

    def precharge(self, costs, *, reason=None):
        """Atomically charge every supplied dimension, or charge none.

        Return the fsynced journal receipt. Only after this call succeeds may
        the host execute the operation. An interrupted journal write blocks
        subsequent operations instead of recovering/freeing that charge.
        """
        costs = _counters(costs)
        if set(costs) - set(self._limits):
            raise ValueError("Unknown budget dimension")
        if reason is not None and (type(reason) is not str or len(reason) > 1024):
            raise ValueError("reason must be a short string or None")
        with flock(self._lock):
            used = self._spent(self._journal.verify())
            if any(used[key] + cost > self._limits[key] for key, cost in costs.items()):
                raise BudgetExceeded("Precharge would exceed frozen limits")
            return self._journal.append({"kind": "charge", "costs": costs, "reason": reason})
