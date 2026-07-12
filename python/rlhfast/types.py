from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any


@dataclass(slots=True)
class RewardRequest:
    prompt: str
    response: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RewardResult:
    reward: float
    latency_ms: float
    token_count: int
    used_zero_copy: bool
    metadata: dict[str, Any] = field(default_factory=dict)


class Timer:
    def __enter__(self) -> "Timer":
        self._start = perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self.elapsed_ms = (perf_counter() - self._start) * 1000.0
