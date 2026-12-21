# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2,<3"]
# ///

"""Visualize one causal attention head with hand-picked vectors."""

import argparse
import math

import numpy as np
from numpy.typing import NDArray


def softmax_rows(scores: NDArray) -> NDArray:
    """Normalize each row, assuming at least one finite score per row."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def causal_attention(
    queries: NDArray, keys: NDArray, values: NDArray
) -> tuple[NDArray, NDArray]:
    """Return output vectors and weights for one head over one sequence."""
    scores = (queries @ keys.T) / math.sqrt(queries.shape[1])
    visible = np.tri(*scores.shape, dtype=bool)
    weights = softmax_rows(np.where(visible, scores, -np.inf))
    return weights @ values, weights


def check_attention() -> None:
    queries = np.array([[1.0, 0.0], [1.0, 0.0]])
    keys = np.array([[0.0, 0.0], [math.log(3) * math.sqrt(2), 0.0]])
    values = np.array([[2.0], [6.0]])
    outputs, weights = causal_attention(queries, keys, values)

    np.testing.assert_allclose(weights, [[1.0, 0.0], [0.25, 0.75]], atol=0)
    np.testing.assert_allclose(outputs, [[2.0], [5.0]])
    np.testing.assert_allclose(weights.sum(axis=1), [1.0, 1.0])

    # These rows have the same score differences despite their magnitudes.
    scores = np.array([[1000.0, 999.0], [-999.0, -1000.0]])
    expected = 1 / (1 + math.exp(-1))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        normalized = softmax_rows(scores)
    np.testing.assert_allclose(normalized, [[expected, 1 - expected]] * 2)
    print("Passed: causal mask, normalized weights, weighted output, stable softmax.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Run deterministic checks")
    if parser.parse_args().check:
        check_attention()
        return

    tokens = ("The", "cat", "sat")
    queries = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    keys = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 0.0]])
    values = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    outputs, weights = causal_attention(queries, keys, values)

    print("Causal attention weights (query -> key)")
    for query_token, row, output in zip(tokens, weights, outputs, strict=True):
        for key_token, weight in zip(tokens, row, strict=True):
            bar = "#" * round(20 * weight)
            print(f"  {query_token:>3} -> {key_token:<3}  {weight:.3f}  {bar}")
        print(f"  {query_token:>3} output vector   [{output[0]:.3f}, {output[1]:.3f}]")


if __name__ == "__main__":
    main()
