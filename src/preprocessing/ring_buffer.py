"""Full-resolution rolling ring buffer for privacy-preserving event-triggered backtracking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BufferedFrame:
    """Single full-resolution frame stored transiently in RAM."""

    frame_number: int
    timestamp_sec: float
    frame_bgr: np.ndarray


class RollingRingBuffer:
    """In-memory rolling buffer keeping the most recent N seconds of full-res frames.

    Frames are discarded automatically once they age out of the window unless an
    event trigger extracts a backtracking slice.
    """

    def __init__(self, max_seconds: float = 30.0, fps: float = 30.0) -> None:
        if max_seconds <= 0:
            raise ValueError("max_seconds must be > 0.")
        self.max_seconds = float(max_seconds)
        self.fps = float(fps) if fps > 0 else 30.0
        max_frames = max(2, int(round(self.max_seconds * self.fps)))
        self._buffer: deque[BufferedFrame] = deque(maxlen=max_frames)

    def push(self, frame_number: int, timestamp_sec: float, frame_bgr: np.ndarray) -> None:
        """Append a full-resolution BGR frame to the ring buffer."""
        self._buffer.append(
            BufferedFrame(
                frame_number=int(frame_number),
                timestamp_sec=float(timestamp_sec),
                frame_bgr=frame_bgr,
            )
        )

    def slice_window(
        self,
        start_sec: float,
        end_sec: float | None = None,
    ) -> list[BufferedFrame]:
        """Return frames in [start_sec, end_sec] in chronological order."""
        if end_sec is None:
            return [f for f in self._buffer if f.timestamp_sec >= start_sec]
        return [f for f in self._buffer if start_sec <= f.timestamp_sec <= end_sec]

    def get_all(self) -> list[BufferedFrame]:
        """Return all frames currently in the ring buffer."""
        return list(self._buffer)

    def clear(self) -> None:
        """Discard all buffered frames immediately."""
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)
