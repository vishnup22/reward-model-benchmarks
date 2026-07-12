from __future__ import annotations

from dataclasses import dataclass

from rlhfast.types import RewardRequest, RewardResult


@dataclass(slots=True)
class FastAPIBaseline:
    overhead_ms: float = 1.5

    def score(self, request: RewardRequest) -> RewardResult:
        token_count = len((request.prompt + " " + request.response).split())
        reward = token_count / 100.0
        return RewardResult(
            reward=reward,
            latency_ms=self.overhead_ms + token_count * 0.02,
            token_count=token_count,
            used_zero_copy=False,
            metadata={"system": "fastapi_hf"},
        )
