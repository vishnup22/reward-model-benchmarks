from __future__ import annotations

from dataclasses import dataclass

from rlhfast.engine import RewardEngine
from rlhfast.types import RewardRequest


@dataclass(slots=True)
class OpenRLHFRewardAdapter:
    engine: RewardEngine

    def score_pairs(self, prompts: list[str], responses: list[str]) -> list[float]:
        requests = [
            RewardRequest(prompt=prompt, response=response)
            for prompt, response in zip(prompts, responses, strict=True)
        ]
        return [result.reward for result in self.engine.score_batch(requests)]
