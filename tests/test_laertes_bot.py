from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import ClassVar

import pytest
from openai.types.chat import ChatCompletionMessageParam

from bot.agents.react_loop import ReactLoop
from bot.config import BotConfig, Refinements, load_config
from bot.debate import engine as debate_engine
from bot.debate.engine import (
    ChainResult,
    QuestionContext,
    _apply_binary_safety_clamp,
    aggregate_chains,
    combine_pair,
    has_converged,
)
from bot.llm.client import LLMClient, Model
from bot.llm.limits import RequestBudget
from bot.models import BinaryForecast, CritiqueReview, MultipleChoiceForecast, NumericForecast
from bot.search.cache import SearchCache


class BinaryQuestion:
    question_text = "Will the event happen?"
    resolution_criteria = "Resolve yes if it happens."
    scheduled_resolution_time = None
    close_time = None
    open_time = None


class MultipleChoiceQuestion:
    question_text = "Which option?"
    resolution_criteria = ""
    scheduled_resolution_time = None
    close_time = None
    open_time = None
    options: ClassVar[list[str]] = ["A", "B"]


class NumericQuestion:
    question_text = "What value?"
    resolution_criteria = ""
    scheduled_resolution_time = None
    close_time = None
    open_time = None
    lower_bound = 0.0
    upper_bound = 100.0
    open_lower_bound = False
    open_upper_bound = False


def _numeric(values: list[float]) -> NumericForecast:
    keys = ("5", "10", "20", "40", "60", "80", "90", "95")
    return NumericForecast(percentiles=dict(zip(keys, values, strict=True)), rationale="Forecast rationale")


def _chain(result: object, *, converged: bool = True) -> ChainResult:
    assert isinstance(result, (BinaryForecast, MultipleChoiceForecast, NumericForecast))
    return ChainResult(result, result, result, result, converged)


def test_binary_convergence_supports_absolute_and_logit_thresholds() -> None:
    context = QuestionContext.from_question(BinaryQuestion())
    assert has_converged(
        BinaryForecast(probability=0.61, rationale="r"), BinaryForecast(probability=0.649, rationale="r"), context
    )
    assert has_converged(
        BinaryForecast(probability=0.90, rationale="r"), BinaryForecast(probability=0.92, rationale="r"), context
    )
    assert not has_converged(
        BinaryForecast(probability=0.99, rationale="r"), BinaryForecast(probability=0.90, rationale="r"), context
    )


def test_multiple_choice_convergence_checks_every_option() -> None:
    context = QuestionContext.from_question(MultipleChoiceQuestion())
    f = MultipleChoiceForecast(probabilities={"A": 0.60, "B": 0.40}, rationale="r")
    near = MultipleChoiceForecast(probabilities={"A": 0.65, "B": 0.35}, rationale="r")
    far = MultipleChoiceForecast(probabilities={"A": 0.66, "B": 0.34}, rationale="r")
    assert has_converged(f, near, context)
    assert not has_converged(f, far, context)


def test_numeric_convergence_uses_middle_percentile_proxy_and_tails() -> None:
    context = QuestionContext.from_question(NumericQuestion())
    f = _numeric([5, 10, 20, 40, 60, 80, 90, 95])
    near = _numeric([7, 12, 22, 42, 62, 82, 92, 97])
    wide_tail = _numeric([7, 20, 22, 42, 62, 82, 92, 97])
    assert has_converged(f, near, context)
    assert not has_converged(f, wide_tail, context)


def test_pair_and_chain_aggregation_normalize_mc_and_median_numeric() -> None:
    mc_context = QuestionContext.from_question(MultipleChoiceQuestion())
    mc_a = MultipleChoiceForecast(probabilities={"A": 0.8, "B": 0.2}, rationale="a")
    mc_b = MultipleChoiceForecast(probabilities={"A": 0.4, "B": 0.6}, rationale="b")
    pair = combine_pair(mc_a, mc_b, mc_context)
    assert isinstance(pair, MultipleChoiceForecast)
    assert pair.probabilities["A"] == pytest.approx(0.6)
    assert pair.probabilities["B"] == pytest.approx(0.4)
    mc_final = aggregate_chains([_chain(mc_a), _chain(mc_b)], mc_context)
    assert isinstance(mc_final, MultipleChoiceForecast)
    assert sum(mc_final.probabilities.values()) == pytest.approx(1.0)
    assert min(mc_final.probabilities.values()) >= 0.01

    numeric_context = QuestionContext.from_question(NumericQuestion())
    low, high = _numeric([10, 20, 30, 40, 50, 60, 70, 80]), _numeric([20, 30, 40, 50, 60, 70, 80, 90])
    result = aggregate_chains([_chain(low), _chain(high)], numeric_context)
    assert isinstance(result, NumericForecast)
    assert result.percentiles["40"] == 45


def test_binary_safety_clamp_requires_citation_and_determination_claim() -> None:
    assert _apply_binary_safety_clamp(0.999, "No sources") == 0.98
    assert _apply_binary_safety_clamp(0.999, "Essentially determined, see https://example.test") == 0.995


def test_debate_engine_keeps_forecaster_and_restarts_critics(monkeypatch, tmp_path) -> None:
    config = BotConfig.model_validate(
        {
            "chains": 1,
            "debate_rounds": 2,
            "forecaster_models": [{"provider": "nvidia", "model": "nvidia/model"}],
            "critic_models": [{"provider": "openrouter", "model": "org/model:free"}],
        }
    )
    seen_forecasts: list[float] = []
    critic_instances: list[object] = []

    class _FakeLLM:
        def role_models(self, role: str, index: int) -> list[Model]:
            return [Model("nvidia" if role == "forecaster" else "openrouter", f"model-{index}")]

        async def fallback_complete(self, models: list[Model], messages: list[ChatCompletionMessageParam]) -> str:
            raise AssertionError("Agents are replaced in this test, so no LLM completion should run")

    class _FakeForecaster:
        async def forecast(
            self, question_prompt: str, schema: type, *, before_date: str | None = None
        ) -> BinaryForecast:
            return BinaryForecast(probability=0.3, rationale="initial")

        async def update(
            self, critique: CritiqueReview, schema: type, *, before_date: str | None = None
        ) -> BinaryForecast:
            return BinaryForecast(probability=0.35, rationale="updated")

    class _FakeCritic:
        def __init__(self) -> None:
            critic_instances.append(self)

        async def review(
            self,
            question_prompt: str,
            current_forecast: BinaryForecast,
            schema: type,
            *,
            blind_enabled: bool,
            before_date: str | None = None,
        ) -> tuple[BinaryForecast, CritiqueReview]:
            seen_forecasts.append(current_forecast.probability)
            proposal = (0.8, 0.35)[len(seen_forecasts) - 1]
            return (
                BinaryForecast(probability=0.5, rationale="blind"),
                CritiqueReview(
                    critique_points=[],
                    proposed_forecast={"probability": proposal},
                    rationale="review",
                ),
            )

    monkeypatch.setattr(debate_engine.ForecasterAgent, "create", lambda *_args, **_kwargs: _FakeForecaster())
    monkeypatch.setattr(debate_engine, "CriticAgent", lambda *_args, **_kwargs: _FakeCritic())

    async def run():
        return await debate_engine.DebateEngine(config, _FakeLLM(), _FakeSearch(), tmp_path).run(BinaryQuestion())

    _, final, chains = asyncio.run(run())
    assert isinstance(final, BinaryForecast)
    assert final.probability == pytest.approx(0.35)
    assert seen_forecasts == [0.3, 0.35]
    assert len(critic_instances) == 2
    assert chains[0].converged


def test_response_schemas_normalize_and_validate_numeric_percentiles() -> None:
    mc = MultipleChoiceForecast(probabilities={"A": 2, "B": 1}, rationale="ok")
    assert sum(mc.probabilities.values()) == pytest.approx(1)
    with pytest.raises(ValueError, match="nondecreasing"):
        NumericForecast(
            percentiles={"5": 5, "10": 10, "20": 20, "40": 40, "60": 35, "80": 80, "90": 90, "95": 95},
            rationale="invalid",
        )
    with pytest.raises(ValueError, match="impact"):
        CritiqueReview.model_validate(
            {
                "critique_points": [{"issue": "wrong", "evidence": "none", "impact": "neutral"}],
                "proposed_forecast": {},
                "rationale": "review",
            }
        )


def test_config_enforces_free_models_and_distinct_model_families() -> None:
    values = {
        "forecaster_models": [{"provider": "nvidia", "model": "nvidia/model"}],
        "critic_models": [{"provider": "openrouter", "model": "org/model:free"}],
    }
    assert BotConfig.model_validate(values).refinements == Refinements()
    with pytest.raises(ValueError, match=":free"):
        BotConfig.model_validate(
            {
                "forecaster_models": [{"provider": "nvidia", "model": "nvidia/model"}],
                "critic_models": [{"provider": "openrouter", "model": "org/model"}],
            }
        )


def test_tournament_id_is_selected_by_environment_or_framework_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("bot.config.load_dotenv", lambda: None)
    monkeypatch.delenv("TOURNAMENT_ID", raising=False)
    assert load_config().tournament_id is None

    monkeypatch.setenv("TOURNAMENT_ID", "33121")
    assert load_config().tournament_id == "33121"


def test_azure_model_choice_and_v1_endpoint() -> None:
    config = BotConfig.model_validate(
        {
            "forecaster_models": [{"provider": "azure", "model": "zai-org--glm-5.2-fp8", "family": "zai"}],
            "critic_models": [{"provider": "azure", "model": "gpt-5.6-sol-1", "family": "openai"}],
        }
    )
    assert config.forecaster_models[0].model == "zai-org--glm-5.2-fp8"
    with pytest.raises(ValueError, match="different model families"):
        BotConfig.model_validate(
            {
                "forecaster_models": [{"provider": "azure", "model": "deployment-a", "family": "same"}],
                "critic_models": [{"provider": "azure", "model": "deployment-b", "family": "same"}],
            }
        )
    assert LLMClient.azure_v1_endpoint("https://example.openai.azure.com") == (
        "https://example.openai.azure.com/openai/v1/"
    )
    assert LLMClient.azure_v1_endpoint("https://example.services.ai.azure.com/openai/v1/") == (
        "https://example.services.ai.azure.com/openai/v1/"
    )
    with pytest.raises(ValueError, match="HTTPS"):
        LLMClient.azure_v1_endpoint("http://example.openai.azure.com")


def test_azure_deployment_is_checked_against_v1_catalog(monkeypatch) -> None:
    config = BotConfig.model_validate(
        {
            "forecaster_models": [{"provider": "azure", "model": "zai-org--glm-5.2-fp8", "family": "zai"}],
            "critic_models": [{"provider": "azure", "model": "gpt-5.6-sol-1", "family": "openai"}],
        }
    )
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-test-key")
    requests_seen: list[tuple[str, dict[str, str]]] = []

    class _Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"data": [{"id": "zai-org--glm-5.2-fp8"}, {"id": "gpt-5.6-sol-1"}]}

    def fake_get(url: str, *, headers: dict[str, str], timeout: int) -> _Response:
        requests_seen.append((url, headers))
        return _Response()

    class _NoopBudget:
        async def acquire(self, provider: str) -> None:
            return None

    monkeypatch.setattr("bot.llm.client.requests.get", fake_get)
    client = LLMClient(config, _NoopBudget())
    assert client.available["forecaster"] == [Model("azure", "zai-org--glm-5.2-fp8")]
    assert client.available["critic"] == [Model("azure", "gpt-5.6-sol-1")]
    azure_request = next(request for request in requests_seen if "openai.azure.com" in request[0])
    assert azure_request == (
        "https://example.openai.azure.com/openai/v1/models",
        {"api-key": "azure-test-key"},
    )
    request_parameters: dict[str, object] = {}

    async def fake_completion(**kwargs: object) -> SimpleNamespace:
        request_parameters.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="azure response"))])

    monkeypatch.setattr(client.clients["azure"].chat.completions, "create", fake_completion)
    assert asyncio.run(client.complete(Model("azure", "gpt-5.6-sol-1"), [])) == "azure response"
    assert request_parameters["model"] == "gpt-5.6-sol-1"
    assert "temperature" not in request_parameters


class _FakeLLM:
    async def fallback_complete(self, models: list[Model], messages: list[ChatCompletionMessageParam]) -> str:
        has_results = False
        for message in messages:
            content = message.get("content")
            if message.get("role") == "user" and isinstance(content, str) and content.startswith("Search results:"):
                has_results = True
                break
        return (
            '{"action":"search","queries":["latest status"]}'
            if not has_results
            else ('{"action":"final","response":{"probability":0.7,"rationale":"reasoned"}}')
        )


class _FakeSearch:
    def __init__(self) -> None:
        self.queries: list[str] = []

    async def search(self, query: str, *, before_date: str | None = None) -> list[dict[str, str]]:
        self.queries.append(query)
        return [{"title": "source", "url": "https://example.test", "date": "", "snippet": "evidence"}]

    async def fetch(self, url: str) -> str:
        return "page"


def test_react_loop_uses_search_then_returns_validated_final() -> None:
    async def run() -> BinaryForecast:
        messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": "system"}]
        messages.append({"role": "user", "content": "question"})
        return await ReactLoop(_FakeLLM(), _FakeSearch()).run(
            [Model("nvidia", "nvidia/model")], messages, BinaryForecast
        )

    result = asyncio.run(run())
    assert result.probability == 0.7


def test_react_loop_stops_tools_after_search_turn_limit() -> None:
    class _KeepsSearching(_FakeLLM):
        calls = 0

        async def fallback_complete(self, models: list[Model], messages: list[ChatCompletionMessageParam]) -> str:
            self.calls += 1
            if self.calls < 3:
                return '{"action":"search","queries":["another query"]}'
            return '{"action":"final","response":{"probability":0.6,"rationale":"reasoned"}}'

    async def run() -> tuple[BinaryForecast, _KeepsSearching, _FakeSearch]:
        llm = _KeepsSearching()
        search = _FakeSearch()
        messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": "system"}]
        result = await ReactLoop(llm, search, max_search_turns=1).run(
            [Model("nvidia", "nvidia/model")], messages, BinaryForecast
        )
        return result, llm, search

    result, llm, search = asyncio.run(run())
    assert result.probability == 0.6
    assert llm.calls == 3
    assert search.queries == ["another query"]


def test_request_budget_enforces_persistent_daily_cap(tmp_path) -> None:
    async def run() -> None:
        budget = RequestBudget(tmp_path / "counts.sqlite", daily_limit=1, rate=100)
        await budget.acquire("nvidia")
        with pytest.raises(RuntimeError, match="Daily request cap"):
            await budget.acquire("nvidia")
        await budget.acquire("openrouter")

    asyncio.run(run())


def test_search_cache_is_shared_and_date_scoped(tmp_path) -> None:
    cache = SearchCache(tmp_path / "search.sqlite")
    cache.put("question query", [{"url": "https://example.test", "snippet": "evidence"}])
    cache.put("empty result", [])
    assert cache.get("question query") == [{"url": "https://example.test", "snippet": "evidence"}]
    assert cache.get("different query") is None
    assert cache.get("empty result") is None
