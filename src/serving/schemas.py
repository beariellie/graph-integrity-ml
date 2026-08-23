"""Pydantic request / response models — single source of truth for the API shape.

WHY pydantic (and not plain dict serialization):
  * Validation at the edge — malformed requests are rejected before they reach
    any model code. `account_id` must be an int, `k` must be 1-100.
  * Auto-generated OpenAPI spec at /docs — recruiters and integrators get
    a live API reference without you writing one.
  * Consistent field names across every endpoint.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ScoreRequest(BaseModel):
    account_id: int = Field(..., ge=0, description="Node ID in the ingested graph")
    model: str = Field("xgboost", pattern="^(xgboost|graphsage)$",
                       description="Which model to score against")


class ScoreResponse(BaseModel):
    account_id: int
    model: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    cached: bool


class SimilarRequest(BaseModel):
    account_id: int = Field(..., ge=0)
    k: int = Field(10, ge=1, le=100)


class SimilarNeighbor(BaseModel):
    account_id: int
    cosine_similarity: float


class SimilarResponse(BaseModel):
    account_id: int
    k: int
    neighbors: list[SimilarNeighbor]
    cached: bool


class HealthResponse(BaseModel):
    status: str
    postgres: bool
    redis: bool
    xgb_loaded: bool
    graphsage_loaded: bool
    faiss_loaded: bool
