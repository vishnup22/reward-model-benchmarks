from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from rlhfast.types import RewardRequest, RewardResult, Timer


@dataclass
class TorchCompileBaseline:
    """Real torch.compile()-wrapped Hugging Face reward-model inference.

    CPU-only on this reference machine (see configs/hardware/reference_machine.yaml) --
    there is no synthetic latency/reward formula here, every score() call runs the model.
    """

    model_name: str = "OpenAssistant/reward-model-deberta-v3-large-v2"
    device: str = "cpu"
    local_files_only: bool = True

    def __post_init__(self) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=self.local_files_only)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, local_files_only=self.local_files_only
        )
        model.eval()
        model.to(self.device)
        self._model = torch.compile(model)
        self._warm_up()

    def _warm_up(self) -> None:
        # torch.compile traces (and re-traces on new shapes) on first call;
        # warm up so per-request latency doesn't include compilation cost.
        inputs = self._tokenizer("warmup prompt", "warmup response", return_tensors="pt")
        with torch.no_grad():
            self._model(**{key: value.to(self.device) for key, value in inputs.items()})

    def score(self, request: RewardRequest) -> RewardResult:
        inputs = self._tokenizer(request.prompt, request.response, return_tensors="pt", truncation=True)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with Timer() as timer, torch.no_grad():
            logits = self._model(**inputs).logits
        reward = float(logits[0].reshape(-1)[0].item())
        return RewardResult(
            reward=reward,
            latency_ms=timer.elapsed_ms,
            token_count=int(inputs["input_ids"].shape[-1]),
            used_zero_copy=False,
            metadata={"system": "torch_compile"},
        )

    def score_batch(self, requests: list[RewardRequest]) -> list[RewardResult]:
        if not requests:
            return []
        inputs = self._tokenizer(
            [request.prompt for request in requests],
            [request.response for request in requests],
            return_tensors="pt",
            truncation=True,
            padding=True,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with Timer() as timer, torch.no_grad():
            logits = self._model(**inputs).logits
        rewards = logits[:, 0].detach().cpu().tolist()
        token_counts = inputs["attention_mask"].sum(dim=1).tolist()
        return [
            RewardResult(
                reward=reward,
                latency_ms=timer.elapsed_ms,
                token_count=int(token_count),
                used_zero_copy=False,
                metadata={"system": "torch_compile", "batch_size": len(requests)},
            )
            for reward, token_count in zip(rewards, token_counts)
        ]
