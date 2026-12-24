"""Shared experiment budgets and conservative paired-workflow comparison."""

from dataclasses import dataclass
from math import isfinite
from statistics import median
from time import monotonic
from typing import Literal

from forgemesh.inference.contracts import Generation, StructuredModelClient
from forgemesh.inference.deadline import Deadline, use_deadline
from forgemesh.inference.errors import InferenceError
from forgemesh.inference.token_budget import estimate_prompt_tokens, estimate_schema_tokens, estimate_text_tokens


class EvaluationBudgetExceeded(InferenceError):
    pass


@dataclass(frozen=True)
class EvaluationBudget:
    max_model_calls: int = 3
    max_tokens: int = 16000
    max_seconds: float = 60
    max_output_tokens: int = 512

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 1 for value in (
            self.max_model_calls, self.max_tokens, self.max_output_tokens,
        )):
            raise ValueError("Model-call and token limits must be positive integers.")
        if not isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError("Trial wall-time limit must be positive and finite.")
        if self.max_output_tokens >= self.max_tokens:
            raise ValueError("The trial must reserve tokens for model input.")


class TrialMeter:
    def __init__(self, budget: EvaluationBudget, *, scripted: bool):
        self.budget = budget
        self.scripted = scripted
        self.deadline = Deadline(monotonic() + budget.max_seconds, monotonic)
        self.model_calls = 0
        self.input_tokens: int | None = 0
        self.output_tokens: int | None = 0

    def generate(self, client: StructuredModelClient, prompt: str, *, schema: dict) -> Generation:
        self.deadline.remaining()
        if self.model_calls >= self.budget.max_model_calls:
            raise EvaluationBudgetExceeded("Model-call budget exhausted.")
        reserved = estimate_prompt_tokens(prompt) + estimate_schema_tokens(schema) + self.budget.max_output_tokens
        if self.input_tokens is None or self.output_tokens is None:
            raise EvaluationBudgetExceeded("Model token usage is unavailable.")
        if self.input_tokens + self.output_tokens + reserved > self.budget.max_tokens:
            raise EvaluationBudgetExceeded("Insufficient token budget for the next call.")
        self.model_calls += 1
        try:
            with use_deadline(self.deadline):
                result = client.generate(prompt, schema=schema)
        except (InferenceError, ValueError):
            if not self.scripted:
                self.input_tokens = self.output_tokens = None
            raise
        incoming = estimate_prompt_tokens(prompt) + estimate_schema_tokens(schema) if self.scripted else result.input_tokens
        outgoing = estimate_text_tokens(result.content) if self.scripted else result.output_tokens
        if incoming is None or outgoing is None:
            self.input_tokens = self.output_tokens = None
            raise EvaluationBudgetExceeded("Model token usage is unavailable.")
        self.input_tokens += incoming
        self.output_tokens += outgoing
        if self.input_tokens + self.output_tokens > self.budget.max_tokens:
            raise EvaluationBudgetExceeded("Model token budget exhausted.")
        self.deadline.remaining()
        return result


@dataclass(frozen=True)
class TrialResult:
    condition: Literal["baseline", "roles"]
    pair: int
    base_commit: str
    solved: bool
    source_unchanged: bool
    elapsed_seconds: float
    model_calls: int
    input_tokens: int | None
    output_tokens: int | None
    candidate_sha256: str | None
    regression: bool | None
    review_findings: int | None
    failure: str | None


def summarize_trials(rows: list[TrialResult]) -> dict:
    if not rows:
        raise ValueError("At least one trial is required.")
    inputs = [row.input_tokens for row in rows]
    outputs = [row.output_tokens for row in rows]
    return {
        "attempts": len(rows),
        "solved": sum(row.solved for row in rows),
        "valid_candidates": sum(row.candidate_sha256 is not None for row in rows),
        "regressions": sum(row.regression is True for row in rows),
        "regression_evaluated": sum(row.regression is not None for row in rows),
        "median_seconds": median(row.elapsed_seconds for row in rows),
        "model_calls": sum(row.model_calls for row in rows),
        "input_tokens": None if None in inputs else sum(inputs),
        "output_tokens": None if None in outputs else sum(outputs),
    }


def choose_workflow(baseline: list[TrialResult], roles: list[TrialResult]) -> str:
    """Retain baseline unless roles improve paired success with no measured trade-off."""
    if [(row.pair, row.base_commit) for row in baseline] != [(row.pair, row.base_commit) for row in roles]:
        raise ValueError("Evaluation must compare matching pairs and pinned revisions.")
    left, right = summarize_trials(baseline), summarize_trials(roles)
    if (
        all(row.source_unchanged for row in (*baseline, *roles))
        and right["solved"] > left["solved"]
        and right["regressions"] <= left["regressions"]
        and right["median_seconds"] <= left["median_seconds"]
    ):
        return "promote_roles"
    return "retain_baseline"
