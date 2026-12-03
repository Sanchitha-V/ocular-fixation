"""Dwell-time fixation detector.

A *dwell activation* fires when gaze stays on the same target continuously for
at least ``fixation_dwell_threshold`` seconds; the timer then re-arms.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional


class AttentionTracker:
    def __init__(self, fixation_dwell_threshold: float = 0.60):
        if fixation_dwell_threshold <= 0:
            raise ValueError("fixation_dwell_threshold must be > 0")
        self.dwell_threshold = fixation_dwell_threshold
        self.last_target_id: Optional[int] = None
        self.target_entry_time: Optional[float] = None
        self.fixation_count = 0
        self.total_dwell_time = 0.0

    def update_dwell(self, current_target_id: Optional[int], now: Optional[float] = None) -> Dict[str, Any]:
        """Feed the current target (or ``None``); ``now`` is injectable for tests/replay."""
        now = time.perf_counter() if now is None else now
        progress, activated = 0.0, False

        if current_target_id is None:
            self.last_target_id = self.target_entry_time = None
        elif current_target_id != self.last_target_id:
            self.last_target_id, self.target_entry_time = current_target_id, now
        else:
            elapsed = max(0.0, now - self.target_entry_time)
            progress = min(1.0, elapsed / self.dwell_threshold)
            if elapsed >= self.dwell_threshold:
                activated = True
                self.fixation_count += 1
                self.total_dwell_time += elapsed
                self.target_entry_time = now  # re-arm

        return {
            "target_id": current_target_id,
            "dwell_progress": progress,
            "activated": activated,
            "total_fixations": self.fixation_count,
        }
