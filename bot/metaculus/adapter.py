from __future__ import annotations

import asyncio
import itertools
import json
import logging
import math
import statistics
from pathlib import Path
from typing import Any

from forecasting_tools import NumericDistribution
from forecasting_tools.data_models.binary_report import BinaryReport
from forecasting_tools.data_models.multiple_choice_report import (
    MultipleChoiceReport,
    PredictedOption,
    PredictedOptionList,
)
from forecasting_tools.data_models.numeric_report import NumericReport, Percentile
from forecasting_tools.helpers.metaculus_client import ApiFilter, MetaculusClient

from bot.config import BotConfig
from bot.debate.engine import ChainResult, DebateEngine, QuestionContext, aggregate_chains
from bot.llm.client import LLMClient
from bot.models import PERCENTILES
from bot.search.service import SearchService

logger = logging.getLogger(__name__)


def build_report(
    context: QuestionContext,
    forecast: Any,
    chains: list[ChainResult],
    search_events: list[dict[str, object]],
) -> Any:
    convergence = sum(result.converged for result in chains)
    sources: dict[str, tuple[str, str]] = {}
    for event in search_events:
        results = event.get("results")
        if isinstance(results, list):
            for result in results:
                if isinstance(result, dict) and result.get("url"):
                    sources[str(result["url"])] = (str(result.get("title", "")), str(result.get("date", "")))
        if event.get("fetch_url"):
            url = str(event["fetch_url"])
            sources[url] = (url, "")
    source_markdown = (
        "\n".join(
            f"- [{title or url}]({url})" + (f" — published {date}" if date else "")
            for url, (title, date) in sources.items()
        )
        or "- No dated web sources were returned."
    )
    summary = (
        f"# Summary\nLaertes-style critic debate completed {len(chains)} chain(s); "
        f"{convergence} converged. The final forecast combines the last independent "
        "forecaster and critic estimates in each chain.\n\n"
        "# Research\n"
        + "\n\n".join(
            f"## Chain {index + 1}\nInitial forecast: {result.initial.model_dump_json()}\n"
            f"Final critic: {result.final_critic.model_dump_json()}\n"
            f"Forecaster update: {result.final_forecaster.model_dump_json()}"
            for index, result in enumerate(chains)
        )
        + "\n\n# Forecast\n"
        + forecast.rationale
        + "\n\nFinal structured forecast: "
        + forecast.model_dump_json()
        + "\n\n### Key sources\n"
        + source_markdown
    )
    question = context.source
    if context.kind == "binary":
        return BinaryReport(question=question, prediction=forecast.probability, explanation=summary)
    if context.kind == "multiple_choice":
        prediction = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name=option, probability=probability)
                for option, probability in forecast.probabilities.items()
            ]
        )
        return MultipleChoiceReport(question=question, prediction=prediction, explanation=summary)
    percentiles = [Percentile(percentile=int(key) / 100, value=forecast.percentiles[key]) for key in PERCENTILES]
    distribution = NumericDistribution.from_question(percentiles, question)
    return NumericReport(question=question, prediction=distribution, explanation=summary)


def write_transcript(
    logs_dir: Path,
    question_id: str,
    *,
    context: QuestionContext,
    forecast: Any,
    chains: list[ChainResult],
    llm_events: list[dict[str, object]],
    search_events: list[dict[str, object]],
) -> Path:
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / f"{question_id}.json"
    payload = {
        "question_id": question_id,
        "question": context.prompt(),
        "forecast": forecast.model_dump(),
        "chains": [
            {
                "initial": chain.initial.model_dump(),
                "final_forecaster": chain.final_forecaster.model_dump(),
                "final_critic": chain.final_critic.model_dump(),
                "combined": chain.result.model_dump(),
                "converged": chain.converged,
            }
            for chain in chains
        ],
        "llm_calls": llm_events,
        "searches_and_fetches": search_events,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_failure_transcript(
    logs_dir: Path,
    question_id: str,
    *,
    question: Any,
    error: Exception,
    llm_events: list[dict[str, object]],
    search_events: list[dict[str, object]],
) -> Path:
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / f"{question_id}.json"
    payload = {
        "question_id": question_id,
        "question": str(getattr(question, "question_text", question)),
        "error": f"{type(error).__name__}: {error}",
        "llm_calls": llm_events,
        "searches_and_fetches": search_events,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


class MetaculusAdapter:
    def __init__(
        self,
        config: BotConfig,
        llm: LLMClient,
        search: SearchService,
        logs_dir: Path,
        *,
        update_existing: bool = False,
        dry_run: bool = False,
    ) -> None:
        self.config = config
        self.engine = DebateEngine(config, llm, search, logs_dir)
        self.logs_dir = logs_dir
        self.llm, self.search = llm, search
        self.update_existing = update_existing or config.update_existing
        self.dry_run = dry_run
        self.metaculus_client = MetaculusClient()

    def fetch_questions(self, mode: str, question_urls: list[str] | None = None) -> list[Any]:
        if mode == "test_questions":
            if not question_urls:
                raise ValueError("Provide at least one --question-url in test_questions mode")
            return [self.metaculus_client.get_question_by_url(url) for url in question_urls]
        tournament_id = self.config.tournament_id or MetaculusClient.CURRENT_MINIBENCH_ID
        if mode == "backtest":
            return asyncio.run(
                self.metaculus_client.get_questions_matching_filter(
                    ApiFilter(allowed_tournaments=[tournament_id], allowed_statuses=["resolved"]),
                    num_questions=50,
                    error_if_question_target_missed=False,
                )
            )
        if mode != "tournament":
            raise ValueError(f"Unknown run mode: {mode}")
        return self.metaculus_client.get_all_open_questions_from_tournament(tournament_id)

    async def forecast_questions(self, questions: list[Any]) -> list[tuple[Any, Any, list[ChainResult]]]:
        results = []
        for question in questions:
            question_id = str(getattr(question, "id_of_question", None) or getattr(question, "id_of_post", "unknown"))
            if getattr(question, "already_forecasted", False) and not self.update_existing:
                logger.info("Skipping previously forecasted question %s", question_id)
                continue
            llm_start, search_start = len(self.llm.events), len(self.search.events)
            try:
                context, forecast, chains = await self.engine.run(question)
            except Exception as exc:
                logger.exception("Could not forecast question %s", question_id)
                write_failure_transcript(
                    self.logs_dir,
                    question_id,
                    question=question,
                    error=exc,
                    llm_events=self.llm.events[llm_start:],
                    search_events=self.search.events[search_start:],
                )
                continue
            question_search_events = self.search.events[search_start:]
            report = build_report(context, forecast, chains, question_search_events)
            write_transcript(
                self.logs_dir,
                question_id,
                context=context,
                forecast=forecast,
                chains=chains,
                llm_events=self.llm.events[llm_start:],
                search_events=question_search_events,
            )
            logger.info("Forecast %s: %s", question_id, forecast.model_dump_json())
            if not self.dry_run:
                await report.publish_report_to_metaculus(metaculus_client=self.metaculus_client)
            results.append((context, forecast, chains))
        return results

    async def backtest(self, questions: list[Any]) -> dict[str, dict[str, float | int | None]]:
        scored: dict[str, list[tuple[float, float]]] = {"forecaster_alone": [], "single_chain": [], "ensemble": []}
        for question in questions:
            if getattr(question, "typed_resolution", None) is None:
                continue
            llm_start, search_start = len(self.llm.events), len(self.search.events)
            try:
                _, ensemble, chains = await self.engine.run(question)
            except Exception as exc:
                logger.exception("Could not backtest question %s", getattr(question, "id_of_question", "unknown"))
                write_failure_transcript(
                    self.logs_dir,
                    str(getattr(question, "id_of_question", None) or getattr(question, "id_of_post", "unknown")),
                    question=question,
                    error=exc,
                    llm_events=self.llm.events[llm_start:],
                    search_events=self.search.events[search_start:],
                )
                continue
            context = QuestionContext.from_question(question)
            forecasts = {
                "forecaster_alone": _combine_initial_forecasts(chains, context),
                "single_chain": chains[0].result,
                "ensemble": ensemble,
            }
            resolution = question.typed_resolution
            for name, forecast in forecasts.items():
                score = _score(forecast, resolution, context)
                if score is not None:
                    scored[name].append(score)
            write_transcript(
                self.logs_dir,
                str(getattr(question, "id_of_question", None) or getattr(question, "id_of_post", "unknown")),
                context=context,
                forecast=ensemble,
                chains=chains,
                llm_events=self.llm.events[llm_start:],
                search_events=self.search.events[search_start:],
            )
        summary = {
            name: {
                "questions": len(values),
                "brier": statistics.mean(score[0] for score in values) if values else None,
                "log_score": statistics.mean(score[1] for score in values) if values else None,
            }
            for name, values in scored.items()
        }
        (self.logs_dir / "backtest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Backtest score summary: %s", summary)
        return summary


def _combine_initial_forecasts(chains: list[ChainResult], context: QuestionContext) -> Any:
    initial_chains = [
        ChainResult(chain.initial, chain.initial, chain.initial, chain.initial, converged=False) for chain in chains
    ]
    return aggregate_chains(initial_chains, context)


def _score(forecast: Any, resolution: Any, context: QuestionContext) -> tuple[float, float] | None:
    if context.kind == "binary":
        probability = min(max(float(forecast.probability), 1e-12), 1 - 1e-12)
        observed = float(bool(resolution))
        return (probability - observed) ** 2, observed * math.log(probability) + (1 - observed) * math.log(
            1 - probability
        )
    if context.kind == "multiple_choice":
        if str(resolution) not in forecast.probabilities:
            return None
        probabilities = forecast.probabilities
        brier = sum((probabilities[key] - float(key == str(resolution))) ** 2 for key in context.options)
        return brier, math.log(max(probabilities[str(resolution)], 1e-12))
    try:
        observed = float(resolution)
    except (TypeError, ValueError):
        return None
    values = forecast.percentiles
    quantiles = sorted((float(key) / 100, float(value)) for key, value in values.items())
    span = (
        (context.upper - context.lower)
        if context.lower is not None and context.upper is not None
        else max(quantiles[-1][1] - quantiles[0][1], 1.0)
    )
    thresholds = (
        [context.lower + span * index / 10 for index in range(1, 10)]
        if context.lower is not None
        else [quantiles[0][1] + span * index / 10 for index in range(1, 10)]
    )
    brier_terms = []
    for threshold in thresholds:
        probability = _cdf_at(quantiles, threshold)
        brier_terms.append((probability - float(observed <= threshold)) ** 2)
    bandwidth = max(span * 0.01, 1e-9)
    probability_mass = max(
        _cdf_at(quantiles, observed + bandwidth / 2) - _cdf_at(quantiles, observed - bandwidth / 2), 1e-12
    )
    log_density = math.log(probability_mass / bandwidth)
    return statistics.mean(brier_terms), log_density


def _cdf_at(quantiles: list[tuple[float, float]], value: float) -> float:
    if value <= quantiles[0][1]:
        return quantiles[0][0]
    if value >= quantiles[-1][1]:
        return quantiles[-1][0]
    for (p0, x0), (p1, x1) in itertools.pairwise(quantiles):
        if x0 <= value <= x1:
            if x1 == x0:
                return (p0 + p1) / 2
            return p0 + (p1 - p0) * (value - x0) / (x1 - x0)
    return 0.5
