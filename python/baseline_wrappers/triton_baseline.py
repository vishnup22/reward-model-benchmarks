from __future__ import annotations

from dataclasses import dataclass

from rlhfast.types import RewardRequest, RewardResult


@dataclass(slots=True)
class TritonBaseline:
    overhead_ms: float = 1.1
    shared_memory: bool = True

    def score(self, request: RewardRequest) -> RewardResult:
        token_count = len((request.prompt + " " + request.response).split())
        transport_penalty = 0.15 if self.shared_memory else 0.45
        reward = token_count / 105.0
        return RewardResult(
            reward=reward,
            latency_ms=self.overhead_ms + transport_penalty + token_count * 0.012,
            token_count=token_count,
            used_zero_copy=False,
            metadata={"system": "triton", "shared_memory": self.shared_memory},
        )
