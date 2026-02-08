from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ProgressTracker:
    total: int = 0
    completed: int = 0
    stage: str = "idle"
    status: str = "idle"
    updated_at: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set_total(self, total: int) -> None:
        with self.lock:
            self.total = max(int(total), 0)
            self.updated_at = time.time()

    def advance(self, step: int = 1) -> None:
        with self.lock:
            self.completed = min(self.total, self.completed + int(step)) if self.total else self.completed + int(step)
            self.updated_at = time.time()

    def set_stage(self, stage: str, status: Optional[str] = None) -> None:
        with self.lock:
            self.stage = stage
            if status is not None:
                self.status = status
            self.updated_at = time.time()

    def mark_done(self) -> None:
        with self.lock:
            self.stage = "complete"
            self.status = "done"
            if self.total > 0:
                self.completed = self.total
            self.updated_at = time.time()

    def to_dict(self) -> dict:
        with self.lock:
            pct = 0.0
            if self.total > 0:
                pct = min(1.0, self.completed / self.total)
            return {
                "total": self.total,
                "completed": self.completed,
                "percent": pct,
                "stage": self.stage,
                "status": self.status,
                "updated_at": self.updated_at,
            }
