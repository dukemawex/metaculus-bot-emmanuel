from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

CONFIG_PATH = Path(__file__).with_name("config.yaml")


class ModelChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: Literal["nvidia", "openrouter", "azure"]
    model: str
    family: str | None = None

    @property
    def model_family(self) -> str:
        return self.family or self.provider


class Refinements(BaseModel):
    blind_critic: bool = True
    ensemble_chains: bool = True
    outside_view_first: bool = True
    status_quo_weighting: bool = True
    safety_clamps: bool = True
    search_cache: bool = True


class BotConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tournament_id: str | None = None
    update_existing: bool = False
    chains: int = Field(default=3, ge=1, le=10)
    debate_rounds: int = Field(default=5, ge=1, le=5)
    max_search_turns: int = Field(default=5, ge=0, le=5)
    max_daily_requests_per_provider: int = Field(default=500, ge=1)
    provider_requests_per_second: dict[str, float] = Field(default_factory=dict)
    forecaster_models: list[ModelChoice]
    critic_models: list[ModelChoice]
    refinements: Refinements = Field(default_factory=Refinements)

    @model_validator(mode="after")
    def validate_models(self) -> BotConfig:
        if not self.forecaster_models or not self.critic_models:
            raise ValueError("Both model lists must have at least one entry")
        if any(
            model.provider == "openrouter" and not model.model.endswith(":free")
            for model in self.forecaster_models + self.critic_models
        ):
            raise ValueError("OpenRouter models must use the :free catalog variant")
        if {model.model_family for model in self.forecaster_models} & {
            model.model_family for model in self.critic_models
        }:
            raise ValueError("Forecaster and critic model lists must use different model families")
        return self


def load_config(path: Path = CONFIG_PATH) -> BotConfig:
    load_dotenv()
    with path.open(encoding="utf-8") as file:
        values = yaml.safe_load(file)
    config = BotConfig.model_validate(values)
    if not config.tournament_id:
        config.tournament_id = os.getenv("TOURNAMENT_ID")
    return config
