"""Shared detection record used across the Waldo pipeline.

A ``Detection`` is one detector's single best guess: the method that produced
it, the bounding box ``(x, y, w, h)`` in the coordinate space of the scene the
detector was given, and a score where higher means more confident.
"""

from typing import NamedTuple, Tuple


class Detection(NamedTuple):
    method: str
    box: Tuple[int, int, int, int]
    score: float
