"""Cross-encoder score requests to a loopback llama.cpp server."""

from collections.abc import Sequence
from math import isfinite
from typing import Protocol

import httpx

from .errors import (
    InferenceConnectionError,
    InferenceServerError,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
)


RERANKER_MODEL = "forgemesh-qwen3-reranker-0.6b"
RERANKER_URL = "http://127.0.0.1:9931"


class Reranker(Protocol):
    async def score(self, query: str, documents: Sequence[str]) -> Sequence[float]:
        """Return one relevance score per document in input order."""
        ...


def validate_scores(scores: Sequence[float], count: int) -> tuple[float, ...]:
    try:
        valid = len(scores) == count and all(type(score) in (int, float) and isfinite(score) for score in scores)
    except (OverflowError, TypeError) as error:
        raise InvalidInferenceResponseError("Reranker returned invalid relevance scores.") from error
    if not valid:
        raise InvalidInferenceResponseError("Reranker returned invalid relevance scores.")
    return tuple(float(score) for score in scores)


class LlamaCppReranker:
    def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._transport = transport

    async def score(self, query: str, documents: Sequence[str]) -> tuple[float, ...]:
        try:
            async with httpx.AsyncClient(
                base_url=RERANKER_URL, timeout=30, trust_env=False, transport=self._transport,
            ) as client:
                response = await client.post("/v1/rerank", json={
                    "model": RERANKER_MODEL, "query": query, "documents": list(documents), "top_n": len(documents),
                })
            response.raise_for_status()
        except httpx.TimeoutException as error:
            raise InferenceTimeoutError("The local reranker timed out.") from error
        except httpx.HTTPStatusError as error:
            raise InferenceServerError(f"The local reranker returned HTTP {error.response.status_code}.") from error
        except httpx.RequestError as error:
            raise InferenceConnectionError(f"Could not communicate with the reranker at {RERANKER_URL}.") from error

        try:
            data = response.json()
        except (ValueError, RecursionError) as error:
            raise InvalidInferenceResponseError("The local reranker returned invalid JSON.") from error
        if not isinstance(data, dict) or data.get("model") != RERANKER_MODEL:
            raise InvalidInferenceResponseError("The local reranker returned an unexpected model.")
        results = data.get("results")
        count = len(documents)
        if not isinstance(results, list) or len(results) != count:
            raise InvalidInferenceResponseError("The local reranker returned an incomplete result set.")

        scores = {}
        for result in results:
            index = result.get("index") if isinstance(result, dict) else None
            if type(index) is not int or not 0 <= index < count or index in scores:
                raise InvalidInferenceResponseError("The local reranker returned an invalid document index.")
            scores[index] = result.get("relevance_score")
        return validate_scores(tuple(scores[index] for index in range(count)), count)
