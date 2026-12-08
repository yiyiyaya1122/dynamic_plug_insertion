"""Deliver timestamped measurements causally in simulation time."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import floor, isfinite


@dataclass(frozen=True)
class SensorMeasurement:
    capture_time_s: float
    available_time_s: float
    sequence_id: int
    frame_id: str
    valid: bool
    data: object


class DelayQueue:
    def __init__(self):
        self._pending = []
        self._order = count()

    def schedule(self, measurement: SensorMeasurement):
        capture = measurement.capture_time_s
        available = measurement.available_time_s
        if not (isfinite(capture) and isfinite(available) and capture <= available):
            raise ValueError("Sensor availability must be finite and at or after capture")
        heappush(self._pending, (available, next(self._order), measurement))

    def ready(self, now_s):
        while self._pending and self._pending[0][0] <= now_s:
            yield heappop(self._pending)[2]


class PeriodicTrigger:
    """Anchor a periodic schedule to simulation time without accumulating drift."""

    def __init__(self, period_s: float):
        if not isfinite(period_s) or period_s <= 0.0:
            raise ValueError("Schedule period must be positive and finite")
        self.period_s = period_s
        self._tick = 0

    def due(self, now_s: float) -> bool:
        tick = floor(now_s / self.period_s + 1e-10)
        if tick < self._tick:
            return False
        self._tick = tick + 1
        return True
