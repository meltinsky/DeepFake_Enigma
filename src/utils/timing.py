"""Append-only CSV log of how long each stage took (evaluation components, pipeline steps, ...)."""

import csv
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

FIELDS = ["timestamp", "stage", "name", "seconds", "detail"]


class TimingLog:
    """record(stage, name, seconds) appends one row; `with log.time(stage, name):` measures a block."""

    def __init__(self, path):
        self.path = Path(path)

    def record(self, stage, name, seconds, detail=""):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.path.exists()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow({"timestamp": datetime.now().isoformat(timespec="seconds"), "stage": stage,
                             "name": name, "seconds": f"{seconds:.2f}", "detail": detail})

    @contextmanager
    def time(self, stage, name, detail=""):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.record(stage, name, time.perf_counter() - started, detail)
