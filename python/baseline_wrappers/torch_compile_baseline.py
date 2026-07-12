from __future__ import annotations

from dataclasses import dataclass

from rlhfast.types import RewardRequest, RewardResult


@dataclass(slots=True)
class TorchCompileBaseline:
    overhead_ms: float = 0.9

    def score(self, request: RewardRequest) -> RewardResult:
        token_count = len((request.prompt + " " + request.response).split())
        reward = token_count / 110.0
        return RewardResult(
            reward=reward,
            latency_ms=self.overhead_ms + token_count * 0.015,
            token_count=token_count,
            used_zero_copy=False,
            metadata={"system": "torch_compile"},
        )
