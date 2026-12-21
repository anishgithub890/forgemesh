"""Vector records and cosine similarity for local embeddings."""

from dataclasses import dataclass
from math import fsum, hypot, isfinite


@dataclass(frozen=True)
class Embedding:
    model: str
    model_revision: str
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.model_revision.strip():
            raise ValueError("Embedding model and revision are required.")
        try:
            values = tuple(self.values)
            valid = all(type(value) in (int, float) and isfinite(value) for value in values)
        except (OverflowError, TypeError) as error:
            raise ValueError("Embedding values must be finite numbers.") from error
        if not valid:
            raise ValueError("Embedding values must be finite numbers.")
        if not any(values):
            raise ValueError("Cosine similarity requires a nonzero embedding.")
        object.__setattr__(self, "values", values)

    @property
    def dimensions(self) -> int:
        return len(self.values)


def cosine_similarity(left: Embedding, right: Embedding) -> float:
    """Compare vectors produced by the same model revision and with equal dimensions."""
    if (left.model, left.model_revision) != (right.model, right.model_revision):
        raise ValueError("Embedding model revisions must match.")
    if left.dimensions != right.dimensions:
        raise ValueError("Embedding dimensions must match.")
    score = fsum(x * y for x, y in zip(_unit(left.values), _unit(right.values), strict=True))
    return max(-1.0, min(1.0, score))


def _unit(values: tuple[float, ...]) -> tuple[float, ...]:
    scale = max(map(abs, values))
    scaled = tuple(value / scale for value in values)
    magnitude = hypot(*scaled)
    return tuple(value / magnitude for value in scaled)
