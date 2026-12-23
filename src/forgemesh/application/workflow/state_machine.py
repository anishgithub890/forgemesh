"""Transition policy for the read-only workflow."""

from enum import StrEnum


class Stage(StrEnum):
    QUEUED = "queued"
    ACTING = "acting"
    FINISHED = "finished"
    REJECTED = "rejected"
    UNRESOLVED = "unresolved"


class UnknownNodeError(ValueError):
    """The requested node does not exist in the workflow."""


class IllegalTransitionError(ValueError):
    """The nodes are known, but the transition is forbidden."""


_TRANSITIONS = {
    Stage.QUEUED: frozenset({Stage.ACTING}),
    Stage.ACTING: frozenset({Stage.FINISHED, Stage.REJECTED, Stage.UNRESOLVED}),
    Stage.FINISHED: frozenset(),
    Stage.REJECTED: frozenset(),
    Stage.UNRESOLVED: frozenset(),
}


def _node(name: str) -> Stage:
    try:
        return Stage(name)
    except ValueError as error:
        raise UnknownNodeError(f"Unknown workflow node {name!r}.") from error


def allowed_transitions(current: str) -> frozenset[Stage]:
    return _TRANSITIONS[_node(current)]


def transition(current: str, target: str) -> Stage:
    source = _node(current)
    destination = _node(target)
    if destination not in _TRANSITIONS[source]:
        raise IllegalTransitionError(f"Cannot transition from {source} to {destination}.")
    return destination
