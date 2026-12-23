"""Pydantic wire schemas and uniform JSON error envelope."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    error_code: str
    field: str | None = None
    message: str
    request_id: str


class TargetCreateResponse(BaseModel):
    target_id: str
    name: str
    image_count: int
    model_version: str


class CandidateItem(BaseModel):
    target_id: str
    name: str
    score: float
    distance: float
    thumbnail_url: str


class IdentifyResponse(BaseModel):
    decision: str  # "match" or "new"
    match: CandidateItem | None = None
    score: float | None = None
    distance: float | None = None
    distance_limit: float
    model_version: str
    nearest: list[CandidateItem] = Field(default_factory=list)
    message: str | None = None


class HealthResponse(BaseModel):
    status: str
    model_version: str
    distance_limit: float
    target_count: int
    image_count: int
    preprocess_hash: str
    model_sha256: str
