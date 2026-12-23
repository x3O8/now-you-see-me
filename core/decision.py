"""Decision rule shared between open-set evaluation and production serving."""

from __future__ import annotations

from dataclasses import dataclass


def similarity_score(distance: float) -> float:
    """Return similarity score = 1 - d in [-1, 1] (higher is closer; never a probability)."""
    return 1.0 - float(distance)


@dataclass(frozen=True)
class DecisionResult:
    """Result of accepting or declining a top candidate against distance limit tau."""

    decision: str  # "match" or "new"
    accepted_target_id: str | None
    nearest_target_id: str | None
    distance: float | None
    score: float | None
    distance_limit: float


def decide(
    nearest_target_id: str | None,
    nearest_distance: float | None,
    distance_limit: float,
) -> DecisionResult:
    """Accept top candidate iff distance <= distance_limit at full precision; else 'new'."""
    tau = float(distance_limit)
    if nearest_target_id is None or nearest_distance is None:
        return DecisionResult(
            decision="new",
            accepted_target_id=None,
            nearest_target_id=None,
            distance=None,
            score=None,
            distance_limit=tau,
        )

    dist = float(nearest_distance)
    score = similarity_score(dist)
    if dist <= tau:
        return DecisionResult(
            decision="match",
            accepted_target_id=str(nearest_target_id),
            nearest_target_id=str(nearest_target_id),
            distance=dist,
            score=score,
            distance_limit=tau,
        )
    return DecisionResult(
        decision="new",
        accepted_target_id=None,
        nearest_target_id=str(nearest_target_id),
        distance=dist,
        score=score,
        distance_limit=tau,
    )
