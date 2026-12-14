from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PERCENTILES = ("5", "10", "20", "40", "60", "80", "90", "95")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BinaryForecast(StrictModel):
    probability: float = Field(ge=0, le=1)
    rationale: str = Field(min_length=1)

    @field_validator("probability")
    @classmethod
    def probability_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Probability must be finite")
        return value


class MultipleChoiceForecast(StrictModel):
    probabilities: dict[str, float]
    rationale: str = Field(min_length=1)

    @field_validator("probabilities")
    @classmethod
    def probabilities_valid(cls, value: dict[str, float]) -> dict[str, float]:
        if not value or any(not math.isfinite(p) or p < 0 for p in value.values()):
            raise ValueError("Probabilities must be finite, non-negative, and non-empty")
        total = sum(value.values())
        if total <= 0:
            raise ValueError("At least one option must have positive probability")
        return {key: p / total for key, p in value.items()}


class NumericForecast(StrictModel):
    percentiles: dict[str, float]
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def percentile_values_valid(self) -> NumericForecast:
        if set(self.percentiles) != set(PERCENTILES):
            raise ValueError(f"Percentiles must have exactly {', '.join(PERCENTILES)} keys")
        values = [self.percentiles[key] for key in PERCENTILES]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("Percentile values must be finite")
        if values != sorted(values):
            raise ValueError("Percentile values must be nondecreasing")
        return self


class CritiquePoint(StrictModel):
    issue: str
    evidence: str
    impact: Literal["raises", "lowers", "widens", "narrows"]


class CritiqueReview(StrictModel):
    critique_points: list[CritiquePoint]
    proposed_forecast: dict[str, object]
    rationale: str


class Action(StrictModel):
    action: Literal["search", "fetch", "final"]
    queries: list[str] | None = None
    url: str | None = None
    response: dict[str, object] | None = None

    @model_validator(mode="after")
    def validate_action_payload(self) -> Action:
        if self.action == "search" and (not self.queries or len(self.queries) > 3):
            raise ValueError("search actions need 1-3 queries")
        if self.action == "fetch" and not self.url:
            raise ValueError("fetch actions need a URL")
        if self.action == "final" and self.response is None:
            raise ValueError("final actions need a response object")
        return self
