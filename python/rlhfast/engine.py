from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from statistics import mean
from typing import Protocol

from .config import EngineConfig
from .types import RewardRequest, RewardResult, Timer


class TokenizerProtocol(Protocol):
    def tokenize(self, request: RewardRequest) -> list[int] | Mapping[str, object]:
        ...


class ScoringBackend(Protocol):
    name: str

    def score(self, features: list[int] | Mapping[str, object]) -> float:
        ...


class SimpleTokenizer:
    def tokenize(self, request: RewardRequest) -> list[int]:
        tokens = (request.prompt + " " + request.response).split()
        return [len(token) + index + 1 for index, token in enumerate(tokens)]


class HuggingFacePairTokenizer:
    def __init__(self, model_name: str, local_files_only: bool = True) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for HuggingFacePairTokenizer. Install transformers and retry."
            ) from exc
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)

    def tokenize(self, request: RewardRequest) -> Mapping[str, object]:
        encoded = self._tokenizer(
            request.prompt,
            request.response,
            return_tensors="pt",
            truncation=True,
            padding=False,
        )
        return encoded

    def tokenize_batch(self, requests: list[RewardRequest]) -> Mapping[str, object]:
        # padding=True handles the batch tensor + attention_mask for us
        return self._tokenizer(
            [request.prompt for request in requests],
            [request.response for request in requests],
            return_tensors="pt",
            truncation=True,
            padding=True,
        )


class MockRewardBackend:
    def __init__(self, name: str = "mock_onnx") -> None:
        self.name = name

    def score(self, token_ids: list[int] | Mapping[str, object]) -> float:
        if isinstance(token_ids, Mapping):
            input_ids = token_ids["input_ids"][0].tolist()
        else:
            input_ids = token_ids
        if not input_ids:
            return 0.0
        return mean(input_ids) / 100.0


class HuggingFaceRewardBackend:
    def __init__(self, model_name: str, device: str = "cpu", local_files_only: bool = True) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification
        except ImportError as exc:
            raise RuntimeError(
                "transformers and torch are required for HuggingFaceRewardBackend. Install them and retry."
            ) from exc
        self.name = "hf_reference"
        self._torch = torch
        self._device = torch.device(device)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            local_files_only=local_files_only,
        )
        self._model.to(self._device)
        self._model.eval()

    def score(self, features: list[int] | Mapping[str, object]) -> float:
        if not isinstance(features, Mapping):
            raise TypeError("HuggingFaceRewardBackend expects tokenized tensor features")
        with self._torch.no_grad():
            inputs = {key: value.to(self._device) for key, value in features.items()}
            logits = self._model(**inputs).logits
        return float(logits[0].reshape(-1)[0].detach().cpu().item())

    def score_batch(self, features: Mapping[str, object]) -> list[float]:
        with self._torch.no_grad():
            inputs = {key: value.to(self._device) for key, value in features.items()}
            logits = self._model(**inputs).logits
        return logits[:, 0].detach().cpu().tolist()


class OnnxRuntimeRewardBackend:
    def __init__(self, model_path: str, providers: list[str] | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is required for OnnxRuntimeRewardBackend. Install onnxruntime and retry."
            ) from exc
        self.name = "onnx_runtime"
        self._session = ort.InferenceSession(model_path, providers=providers or ["CPUExecutionProvider"])
        self._input_names = [item.name for item in self._session.get_inputs()]

    def score(self, features: list[int] | Mapping[str, object]) -> float:
        if not isinstance(features, Mapping):
            raise TypeError("OnnxRuntimeRewardBackend expects tokenized tensor features")
        numpy_inputs = {name: features[name].cpu().numpy() for name in self._input_names if name in features}
        outputs = self._session.run(None, numpy_inputs)
        return float(outputs[0].reshape(-1)[0])

    def score_batch(self, features: Mapping[str, object]) -> list[float]:
        numpy_inputs = {name: features[name].cpu().numpy() for name in self._input_names if name in features}
        outputs = self._session.run(None, numpy_inputs)
        return outputs[0].reshape(outputs[0].shape[0], -1)[:, 0].tolist()


@dataclass(slots=True)
class RewardEngine:
    config: EngineConfig
    tokenizer: TokenizerProtocol
    backend: ScoringBackend

    @classmethod
    def create_default(cls, config: EngineConfig | None = None) -> "RewardEngine":
        config = config or EngineConfig()
        if config.backend_name == "hf_reference":
            tokenizer = HuggingFacePairTokenizer(config.tokenizer_name, config.local_files_only)
            backend = HuggingFaceRewardBackend(config.model_name, config.device, config.local_files_only)
        elif config.backend_name == "onnx_runtime":
            if not config.onnx_model_path:
                raise ValueError("onnx_model_path is required when backend_name='onnx_runtime'")
            tokenizer = HuggingFacePairTokenizer(config.tokenizer_name, config.local_files_only)
            backend = OnnxRuntimeRewardBackend(str(config.onnx_model_path))
        else:
            tokenizer = SimpleTokenizer()
            backend = MockRewardBackend(config.backend_name)
        return cls(config=config, tokenizer=tokenizer, backend=backend)

    def score(self, request: RewardRequest) -> RewardResult:
        with Timer() as timer:
            features = self.tokenizer.tokenize(request)
            reward = self.backend.score(features)
        if isinstance(features, Mapping):
            token_count = int(features["input_ids"].shape[-1])
        else:
            token_count = len(features)
        return RewardResult(
            reward=reward,
            latency_ms=timer.elapsed_ms,
            token_count=token_count,
            used_zero_copy=self.config.enable_zero_copy,
            metadata={"backend": self.backend.name, "model_name": self.config.model_name},
        )

    def score_batch(self, requests: list[RewardRequest]) -> list[RewardResult]:
        if not requests:
            return []
        with Timer() as timer:
            features = self.tokenizer.tokenize_batch(requests)
            rewards = self.backend.score_batch(features)
        # unpadded length per row, not the batch's padded seq_len
        token_counts = features["attention_mask"].sum(dim=1).tolist()
        results = []
        for reward, token_count in zip(rewards, token_counts):
            results.append(
                RewardResult(
                    reward=reward,
                    # everyone in the batch waits for the whole batch
                    latency_ms=timer.elapsed_ms,
                    token_count=int(token_count),
                    used_zero_copy=self.config.enable_zero_copy,
                    metadata={
                        "backend": self.backend.name,
                        "model_name": self.config.model_name,
                        "batch_size": len(requests),
                    },
                )
            )
        return results
