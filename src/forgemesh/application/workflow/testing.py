"""Recommend an approved fixture profile and hand off to independent verification."""

import json
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, ValidationError

from forgemesh.application.patches import PatchCandidate
from forgemesh.application.verification import VerificationReport, verify_fixture_candidate
from forgemesh.executor import SandboxExecutor
from forgemesh.inference.contracts import StructuredModelClient
from forgemesh.inference.errors import InvalidInferenceResponseError
from forgemesh.repository import Snapshot
from forgemesh.verification_fixture import CANDIDATE_PROFILE


class ApprovedProfile(StrEnum):
    STATISTICS = CANDIDATE_PROFILE


class TestRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    profile: ApprovedProfile


class TestRecommendationRejected(InvalidInferenceResponseError):
    """The model did not recommend exactly one approved test profile."""


@dataclass(frozen=True)
class TestingReport:
    recommendation: TestRecommendation
    verification: VerificationReport


def verify_with_recommendation(
    client: StructuredModelClient,
    snapshot: Snapshot,
    candidate: PatchCandidate,
    executor: SandboxExecutor,
    *,
    task: str,
) -> TestingReport:
    """Require an allowlisted recommendation before running the fixed grader."""
    if not task.strip():
        raise ValueError("Testing task cannot be empty.")
    context = json.dumps({"task": task, "candidate_path": candidate.path, "approved_profile": CANDIDATE_PROFILE})
    result = client.generate(
        "Return only the approved candidate test profile in the structured response.\n" + context,
        schema=TestRecommendation.model_json_schema(),
    )
    if not result.complete:
        raise TestRecommendationRejected("The testing recommendation was incomplete.")
    try:
        recommendation = TestRecommendation.model_validate_json(result.content)
    except ValidationError as error:
        raise TestRecommendationRejected(
            "Only the approved profile is accepted. Grading changes are forbidden."
        ) from error

    verification = verify_fixture_candidate(snapshot, candidate, executor)
    return TestingReport(recommendation, verification)
