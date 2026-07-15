from __future__ import annotations

import csv
from pathlib import Path

from rlhfast.types import RewardRequest


def load_requests(dataset_path: Path) -> list[RewardRequest]:
    requests: list[RewardRequest] = []
    with dataset_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            metadata = {"source": row.get("source", "unknown")}
            if row.get("token_count"):
                metadata["token_count"] = row["token_count"]
            requests.append(
                RewardRequest(
                    prompt=row["prompt"],
                    response=row["response"],
                    metadata=metadata,
                )
            )
    return requests
