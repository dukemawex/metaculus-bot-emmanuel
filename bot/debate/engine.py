from __future__ import annotations

import json
import logging
import math
import statistics
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from bot.agents.critic import CriticAgent
from bot.agents.forecaster import ForecasterAgent
from bot.agents.protocols import DebateClient, SearchClient
from bot.config import BotConfig
from bot.models import BinaryForecast, MultipleChoiceForecast, NumericForecast
from metaculus_bot.mc_processing import clamp_and_renormalize_probs

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QuestionContext:
    source: Any
    kind: str
    text: str
    criteria: str
    fine_print: str
    unit: str | None
    resolution_date: str
    open_date: str | None
    options: tuple[str, ...] = ()
    lower: float | None = None
    upper: float | None = None
    open_lower: bool = False
    open_upper: bool = False

    @classmethod
    def from_question(cls, question: Any) -> QuestionContext:
        name = type(question).__name__.lower()
        if "multiplechoice" in name:
            kind = "multiple_choice"
            options_value = getattr(question, "options", None) or []
            options = tuple(str(option) for option in options_value)
        elif "numeric" in name or "discrete" in name:
            kind, options = "numeric", ()
        elif "binary" in name:
            kind, options = "binary", ()
        else:
            raise ValueError(f"Unsupported question type: {type(question).__name__}")
        close = getattr(question, "scheduled_resolution_time", None) or getattr(question, "close_time", None)
        if close is not None and close.tzinfo is None:
            close = close.replace(tzinfo=UTC)
        open_time = getattr(question, "open_time", None)
        return cls(
            source=question,
            kind=kind,
            text=str(question.question_text),
            criteria=str(getattr(question, "resolution_criteria", "") or ""),
            fine_print=str(getattr(question, "fine_print", "") or ""),
            unit=getattr(question, "unit_of_measure", None),
            resolution_date=close.isoformat() if close else "not specified",
            open_date=open_time.date().isoformat() if open_time else None,
            options=options,
            lower=getattr(question, "lower_bound", None),
            upper=getattr(question, "upper_bound", None),
            open_lower=bool(getattr(question, "open_lower_bound", False)),
            open_upper=bool(getattr(question, "open_upper_bound", False)),
        )

    @property
    def schema(self) -> type[BaseModel]:
        return {
            "binary": BinaryForecast,
            "multiple_choice": MultipleChoiceForecast,
            "numeric": NumericForecast,
        }[self.kind]

    def prompt(self) -> str:
        resolution = "not specified"
        if self.resolution_date != "not specified":
            resolution_datetime = datetime.fromisoformat(self.resolution_date)
            remaining_days = max(0.0, (resolution_datetime - datetime.now(UTC)).total_seconds() / 86400)
            resolution = f"{self.resolution_date} ({remaining_days:.1f} days remaining)"
        parts = [
            f"Question: {self.text}",
            f"Resolution criteria: {self.criteria or 'No separate criteria provided.'}",
            f"Fine print: {self.fine_print or 'No additional fine print.'}",
            f"Resolution date: {resolution}",
            f"Today's date: {datetime.now(UTC).date().isoformat()}",
            f"Question type: {self.kind}",
        ]
        if self.options:
            parts.append("Options: " + json.dumps(self.options))
        if self.kind == "numeric":
            parts.append(
                f"Numeric bounds: lower={self.lower} ({'open' if self.open_lower else 'closed'}), "
                f"upper={self.upper} ({'open' if self.open_upper else 'closed'}). "
                f"Unit: {self.unit or 'not specified'}."
            )
        return "\n".join(parts)


@dataclass
class ChainResult:
    initial: BaseModel
    final_forecaster: BaseModel
    final_critic: BaseModel
    result: BaseModel
    converged: bool


def _logit(value: float) -> float:
    bounded = min(max(value, 1e-9), 1 - 1e-9)
    return math.log(bounded / (1 - bounded))


def _logistic(value: float) -> float:
    return 1 / (1 + math.exp(-value))


def _binary(value: BaseModel) -> BinaryForecast:
    if not isinstance(value, BinaryForecast):
        raise TypeError("Expected a binary forecast")
    return value


def _multiple_choice(value: BaseModel) -> MultipleChoiceForecast:
    if not isinstance(value, MultipleChoiceForecast):
        raise TypeError("Expected a multiple-choice forecast")
    return value


def _numeric(value: BaseModel) -> NumericForecast:
    if not isinstance(value, NumericForecast):
        raise TypeError("Expected a numeric forecast")
    return value


def has_converged(forecaster: BaseModel, critic: BaseModel, context: QuestionContext) -> bool:
    if context.kind == "binary":
        f, c = _binary(forecaster).probability, _binary(critic).probability
        return abs(f - c) <= 0.04 + 1e-12 or abs(_logit(f) - _logit(c)) <= 0.25 + 1e-12
    if context.kind == "multiple_choice":
        f_probs, c_probs = _multiple_choice(forecaster).probabilities, _multiple_choice(critic).probabilities
        return set(f_probs) == set(c_probs) and max(abs(f_probs[key] - c_probs[key]) for key in f_probs) <= 0.05 + 1e-12
    f_values, c_values = _numeric(forecaster).percentiles, _numeric(critic).percentiles
    lower = context.lower if context.lower is not None else min(f_values.values())
    upper = context.upper if context.upper is not None else max(f_values.values())
    span = upper - lower
    if span <= 0:
        span = max(abs(lower), abs(upper), 1.0)
    return (
        abs((f_values["40"] + f_values["60"]) / 2 - (c_values["40"] + c_values["60"]) / 2) <= 0.03 * span + 1e-12
        and abs(f_values["10"] - c_values["10"]) <= 0.05 * span + 1e-12
        and abs(f_values["90"] - c_values["90"]) <= 0.05 * span + 1e-12
    )


def _validate_question_forecast(forecast: BaseModel, context: QuestionContext) -> BaseModel:
    if context.kind == "multiple_choice":
        probabilities = _multiple_choice(forecast).probabilities
        if set(probabilities) != set(context.options):
            raise ValueError("Multiple-choice forecast options do not match the question")
        normalized = clamp_and_renormalize_probs([probabilities[option] for option in context.options])
        forecast = MultipleChoiceForecast(
            probabilities=dict(zip(context.options, normalized, strict=True)),
            rationale=_multiple_choice(forecast).rationale,
        )
    if context.kind == "numeric":
        values = _numeric(forecast).percentiles
        if context.lower is not None and not context.open_lower:
            values = {key: max(value, context.lower) for key, value in values.items()}
        if context.upper is not None and not context.open_upper:
            values = {key: min(value, context.upper) for key, value in values.items()}
        forecast = NumericForecast(percentiles=values, rationale=_numeric(forecast).rationale)
    return forecast


def combine_pair(forecaster: BaseModel, critic: BaseModel, context: QuestionContext) -> BaseModel:
    schema = context.schema
    if context.kind == "binary":
        forecaster_binary, critic_binary = _binary(forecaster), _binary(critic)
        p = _logistic((_logit(forecaster_binary.probability) + _logit(critic_binary.probability)) / 2)
        rationale = (
            f"Forecaster rationale: {forecaster_binary.rationale}\n\nCritic rationale: {critic_binary.rationale}"
        )
        return schema.model_validate({"probability": p, "rationale": rationale})
    if context.kind == "multiple_choice":
        forecaster_mc, critic_mc = _multiple_choice(forecaster), _multiple_choice(critic)
        f, c = forecaster_mc.probabilities, critic_mc.probabilities
        if set(f) != set(c):
            raise ValueError("Forecaster and critic returned different multiple-choice options")
        probs = {key: (f[key] + c[key]) / 2 for key in f}
        normalized = clamp_and_renormalize_probs([probs[option] for option in context.options])
        rationale = f"Forecaster rationale: {forecaster_mc.rationale}\n\nCritic rationale: {critic_mc.rationale}"
        return schema.model_validate(
            {
                "probabilities": dict(zip(context.options, normalized, strict=True)),
                "rationale": rationale,
            }
        )
    forecaster_numeric, critic_numeric = _numeric(forecaster), _numeric(critic)
    f, c = forecaster_numeric.percentiles, critic_numeric.percentiles
    values = {key: (f[key] + c[key]) / 2 for key in f}
    rationale = f"Forecaster rationale: {forecaster_numeric.rationale}\n\nCritic rationale: {critic_numeric.rationale}"
    return schema.model_validate({"percentiles": values, "rationale": rationale})


def aggregate_chains(results: list[ChainResult], context: QuestionContext, *, safety_clamps: bool = True) -> BaseModel:
    if not results:
        raise ValueError("At least one successful debate chain is required")
    if context.kind == "binary":
        center = statistics.median(_logit(_binary(result.result).probability) for result in results)
        probability = _logistic(center)
        rationales = [_binary(result.result).rationale for result in results]
        rationale = "\n".join(f"- Chain {i + 1}: {text}" for i, text in enumerate(rationales))
        if safety_clamps:
            probability = _apply_binary_safety_clamp(probability, rationale)
        return BinaryForecast(probability=probability, rationale=rationale)
    if context.kind == "multiple_choice":
        options = set(context.options)
        if any(set(_multiple_choice(result.result).probabilities) != options for result in results):
            raise ValueError("Debate chains returned different multiple-choice options")
        probs = {
            option: statistics.median(_multiple_choice(result.result).probabilities[option] for result in results)
            for option in context.options
        }
        normalized = clamp_and_renormalize_probs([probs[option] for option in context.options])
        rationale = "\n".join(
            f"- Chain {i + 1}: {_multiple_choice(result.result).rationale}" for i, result in enumerate(results)
        )
        return MultipleChoiceForecast(
            probabilities=dict(zip(context.options, normalized, strict=True)),
            rationale=rationale,
        )
    percentile_values = {
        key: statistics.median(_numeric(result.result).percentiles[key] for result in results)
        for key in _numeric(results[0].result).percentiles
    }
    rationale = "\n".join(f"- Chain {i + 1}: {_numeric(result.result).rationale}" for i, result in enumerate(results))
    return NumericForecast(percentiles=percentile_values, rationale=rationale)


def _apply_binary_safety_clamp(probability: float, rationale: str) -> float:
    evidence_cited = "http://" in rationale or "https://" in rationale
    essentially_determined = "essentially determined" in rationale.lower()
    if evidence_cited and essentially_determined:
        return min(max(probability, 0.005), 0.995)
    return min(max(probability, 0.02), 0.98)


class DebateEngine:
    def __init__(self, config: BotConfig, llm: DebateClient, search: SearchClient, logs_dir: Path) -> None:
        self.config, self.llm, self.search, self.logs_dir = config, llm, search, logs_dir

    async def _run_chain(self, context: QuestionContext, chain_index: int) -> ChainResult:
        prompt = context.prompt()
        forecaster_models = self.llm.role_models("forecaster", chain_index)
        forecaster = ForecasterAgent.create(
            llm=self.llm,
            search=self.search,
            models=forecaster_models,
            rounds=self.config.max_search_turns,
            refinements=self.config.refinements,
        )
        initial = _validate_question_forecast(
            await forecaster.forecast(prompt, context.schema, before_date=context.open_date), context
        )
        current = initial
        critic: BaseModel = initial
        converged = False
        for round_index in range(self.config.debate_rounds):
            critic_models = self.llm.role_models("critic", chain_index + round_index)
            reviewer = CriticAgent(self.llm, self.search, critic_models, self.config.max_search_turns)
            _, review = await reviewer.review(
                prompt,
                current,
                context.schema,
                blind_enabled=self.config.refinements.blind_critic,
                before_date=context.open_date,
            )
            critic = _validate_question_forecast(
                context.schema.model_validate({**review.proposed_forecast, "rationale": review.rationale}), context
            )
            if has_converged(current, critic, context):
                converged = True
                break
            current = _validate_question_forecast(
                await forecaster.update(review, context.schema, before_date=context.open_date), context
            )
        if not converged:
            logger.warning("Non-converged question after %d rounds: %s", self.config.debate_rounds, context.text)
        return ChainResult(initial, current, critic, combine_pair(current, critic, context), converged)

    async def run(self, question: Any) -> tuple[QuestionContext, BaseModel, list[ChainResult]]:
        context = QuestionContext.from_question(question)
        chains = self.config.chains if self.config.refinements.ensemble_chains else 1
        successful: list[ChainResult] = []
        failures: list[str] = []
        for index in range(chains):
            try:
                successful.append(await self._run_chain(context, index))
            except Exception as exc:
                logger.exception("Debate chain %d failed for %s", index + 1, context.text)
                failures.append(f"chain {index + 1}: {exc}")
        if not successful:
            raise RuntimeError("All debate chains failed: " + "; ".join(failures))
        if failures:
            logger.error("Some debate chains failed: %s", "; ".join(failures))
        return (
            context,
            aggregate_chains(successful, context, safety_clamps=self.config.refinements.safety_clamps),
            successful,
        )
