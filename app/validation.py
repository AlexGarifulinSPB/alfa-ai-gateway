from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class CandidateValidation(BaseModel):
    """Measured evidence supplied by a benchmark runner before owner approval."""

    suite: str = Field(min_length=1, max_length=200)
    status: Literal["passed", "failed"]
    checks: dict[str, bool] = Field(min_length=1)
    quality_score: int = Field(ge=0, le=100)
    cost_score: int = Field(ge=0, le=100)
    speed_score: int = Field(ge=0, le=100)
    quota_score: int | None = Field(default=None, ge=0, le=100)
    context_tokens: int | None = Field(default=None, gt=0)
    latency_ms: float | None = Field(default=None, gt=0)
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("suite")
    @classmethod
    def validate_suite(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("suite must not be blank")
        return value

    @model_validator(mode="after")
    def passed_requires_every_gate(self) -> "CandidateValidation":
        if self.status == "passed" and not all(self.checks.values()):
            raise ValueError("a passed validation requires every check to pass")
        return self
