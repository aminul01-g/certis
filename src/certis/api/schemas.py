"""Request/response schemas.

Pydantic models are the contract: they validate input, bound the question
length, and pin the response shape that the demo and the tests rely on.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from certis.config import settings


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=settings.max_question_chars)
    alpha: float | None = Field(
        default=None,
        ge=0.001,
        le=0.5,
        description="Target error budget. Omit for the configured default.",
    )

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) < 2:
            raise ValueError("question must contain at least one word")
        return cleaned


class Evidence(BaseModel):
    pid: str
    title: str
    text: str
    rank: int


class AnswerResponse(BaseModel):
    request_id: str
    question: str
    answer: str | None
    committed: bool
    reason: str
    confidence: float
    threshold: float
    alpha: float
    latency_ms: float
    evidence: Evidence | None = None
    retrieved: list[dict[str, float | str]] = Field(default_factory=list)


class RiskBudget(BaseModel):
    alpha: float
    threshold: float
    calib_coverage: float
    calib_bound: float
    n_calib: int


class CurveResponse(BaseModel):
    alpha_grid: list[RiskBudget]
    risk_curve: dict[str, list[float]]
    reader: dict[str, float]
    operating_points: list[dict[str, float | bool]]
    latency: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    version: str
    reader_model: str
    index_size: int


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorBody
