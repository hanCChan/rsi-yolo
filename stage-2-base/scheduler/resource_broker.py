"""Separate API concurrency from local CPU/GPU concurrency."""

from contextlib import contextmanager
import threading


class ResourceBroker:
    def __init__(self, *, evaluation_slots=1, program_slots=2, gpu_slots=1):
        self.limits = {"evaluation": max(1, int(evaluation_slots)),
                       "program": max(1, int(program_slots)),
                       "gpu": max(1, int(gpu_slots))}
        self.evaluation_slots = threading.BoundedSemaphore(self.limits["evaluation"])
        self.program_slots = threading.BoundedSemaphore(self.limits["program"])
        self.gpu_slots = threading.BoundedSemaphore(self.limits["gpu"])
        self.waits = {"evaluation": 0, "program": 0, "gpu": 0}

    @contextmanager
    def _slot(self, name, semaphore):
        if not semaphore.acquire(blocking=False):
            self.waits[name] += 1
            semaphore.acquire()
        try:
            yield
        finally:
            semaphore.release()

    def evaluation(self):
        return self._slot("evaluation", self.evaluation_slots)

    def program(self):
        return self._slot("program", self.program_slots)

    def gpu(self):
        return self._slot("gpu", self.gpu_slots)

    def snapshot(self):
        return {"waits": dict(self.waits), "limits": dict(self.limits)}
