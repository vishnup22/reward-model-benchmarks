from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import requests
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from rlhfast.config import EngineConfig
from rlhfast.engine import RewardEngine
from rlhfast.types import RewardRequest, RewardResult, Timer


class _ScoreRequestBody(BaseModel):
    prompt: str
    response: str


class _ScoreBatchRequestBody(BaseModel):
    items: list[_ScoreRequestBody]


def _build_app(engine: RewardEngine) -> FastAPI:
    app = FastAPI()

    @app.post("/score")
    def score(body: _ScoreRequestBody) -> dict:
        result = engine.score(RewardRequest(prompt=body.prompt, response=body.response))
        return {"reward": result.reward, "token_count": result.token_count}

    @app.post("/score_batch")
    def score_batch(body: _ScoreBatchRequestBody) -> dict:
        batch_requests = [RewardRequest(prompt=item.prompt, response=item.response) for item in body.items]
        results = engine.score_batch(batch_requests)
        return {
            "rewards": [result.reward for result in results],
            "token_counts": [result.token_count for result in results],
        }

    return app


@dataclass
class FastAPIBaseline:
    """Real FastAPI server wrapping the Hugging Face reference reward model,
    scored over live HTTP on localhost so latency includes real request/response
    serialization and transport overhead -- not a synthetic latency formula.
    """

    model_name: str = "OpenAssistant/reward-model-deberta-v3-large-v2"
    host: str = "127.0.0.1"
    port: int = 8731
    local_files_only: bool = True
    device: str = "cpu"

    def __post_init__(self) -> None:
        engine = RewardEngine.create_default(
            EngineConfig(
                backend_name="hf_reference",
                model_name=self.model_name,
                tokenizer_name=self.model_name,
                local_files_only=self.local_files_only,
                device=self.device,
            )
        )
        app = _build_app(engine)
        server_config = uvicorn.Config(app, host=self.host, port=self.port, log_level="warning")
        self._server = uvicorn.Server(server_config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        self._session = requests.Session()
        self._wait_until_ready()

    def _wait_until_ready(self, timeout_s: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_s
        url = f"http://{self.host}:{self.port}/openapi.json"
        while time.monotonic() < deadline:
            try:
                if self._session.get(url, timeout=1.0).status_code == 200:
                    return
            except requests.exceptions.RequestException:
                pass
            time.sleep(0.2)
        raise RuntimeError("FastAPIBaseline server did not become ready in time")

    def score(self, request: RewardRequest) -> RewardResult:
        with Timer() as timer:
            http_response = self._session.post(
                f"http://{self.host}:{self.port}/score",
                json={"prompt": request.prompt, "response": request.response},
                timeout=30.0,
            )
            http_response.raise_for_status()
            payload = http_response.json()
        return RewardResult(
            reward=payload["reward"],
            latency_ms=timer.elapsed_ms,
            token_count=payload["token_count"],
            used_zero_copy=False,
            metadata={"system": "fastapi_hf"},
        )

    def score_batch(self, requests: list[RewardRequest]) -> list[RewardResult]:
        if not requests:
            return []
        with Timer() as timer:
            http_response = self._session.post(
                f"http://{self.host}:{self.port}/score_batch",
                json={"items": [{"prompt": request.prompt, "response": request.response} for request in requests]},
                timeout=60.0,
            )
            http_response.raise_for_status()
            payload = http_response.json()
        # everyone in the batch waits for the whole HTTP round-trip, same
        # convention as the other backends' score_batch (see rlhfast/engine.py).
        return [
            RewardResult(
                reward=reward,
                latency_ms=timer.elapsed_ms,
                token_count=token_count,
                used_zero_copy=False,
                metadata={"system": "fastapi_hf", "batch_size": len(requests)},
            )
            for reward, token_count in zip(payload["rewards"], payload["token_counts"], strict=True)
        ]

    def shutdown(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)
