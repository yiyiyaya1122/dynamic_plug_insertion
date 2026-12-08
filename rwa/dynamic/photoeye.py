"""Fixed beam on the lower track.

The washer datum is `offset_to_reference_m` from the beam along the line.
Travel in +Y triggers when that datum crosses `beam_y + offset`.
"""

from __future__ import annotations


class Photoeye:
    def __init__(self, beam_y_m: float, offset_to_reference_m: float = 0.0, beam_width_m: float = 0.012):
        self.beam_y_m = float(beam_y_m)
        self.offset_to_reference_m = float(offset_to_reference_m)
        self.beam_width_m = float(beam_width_m)

    @property
    def trigger_y_m(self) -> float:
        return self.beam_y_m + self.offset_to_reference_m

    def crosses(self, before_y: float, after_y: float) -> bool:
        """True when the datum passes the trigger plane between the two samples."""
        target = self.trigger_y_m
        return (before_y < target <= after_y) or (after_y < target <= before_y)

    def blocked(self, reference_y: float, half_length_m: float = 0.32) -> bool:
        """The beam hits the washer body, not only the datum."""
        feature = float(reference_y) - self.offset_to_reference_m
        return abs(feature - self.beam_y_m) <= float(half_length_m)

    def to_dict(self) -> dict:
        return {
            "beam_y_m": round(self.beam_y_m, 4),
            "offset_to_reference_m": round(self.offset_to_reference_m, 4),
            "trigger_y_m": round(self.trigger_y_m, 4),
            "beam_width_m": self.beam_width_m,
            "body_half_m": 0.32,
            "note": "光束固定在下层轨道。洗衣机基准点经过触发面时产生一次光电事件，重复经过不另计。",
        }


def photoeye_for_trigger(reference_y_m: float, offset_to_reference_m: float) -> Photoeye:
    """Place the beam so this datum position is exactly the trigger plane."""
    offset = float(offset_to_reference_m)
    return Photoeye(float(reference_y_m) - offset, offset)
