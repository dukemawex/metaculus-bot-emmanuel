from __future__ import annotations

import argparse
import asyncio
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from bot.config import BotConfig, load_config
from bot.llm.client import LLMClient
from bot.llm.limits import ProviderBudgets, RequestBudget
from bot.search.cache import SearchCache
from bot.search.nimble import NimbleFetch, NimbleSearch
from bot.search.service import SearchService
from bot.search.tavily import TavilySearch

logger = logging.getLogger("laertes")


def _arguments(args: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Laertes-style Market Pulse debate forecaster")
    parser.add_argument("--mode", choices=("tournament", "test_questions", "backtest"), default="tournament")
    parser.add_argument("--dry-run", action="store_true", help="Print and log predictions without submitting")
    parser.add_argument("--update", action="store_true", help="Reforecast questions already forecast by this user")
    parser.add_argument(
        "--question-url", action="append", default=[], help="Question URL (test_questions mode; repeatable)"
    )
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs"))
    return parser.parse_args(args)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def _services(config_path: Path, logs_dir: Path) -> tuple[BotConfig, LLMClient, SearchService]:
    config = load_config(config_path)
    model_providers = {choice.provider for choice in config.forecaster_models + config.critic_models}
    provider_credentials = {
        "nvidia": ("NVIDIA_API_KEY",),
        "openrouter": ("OPENROUTER_API_KEY",),
        "azure": ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"),
    }
    required = ["METACULUS_TOKEN", "TAVILY_API_KEY", "NIMBLE_API_KEY"]
    for provider in model_providers:
        required.extend(provider_credentials[provider])
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError("Missing required environment variables: " + ", ".join(missing))
    logs_dir.mkdir(parents=True, exist_ok=True)
    request_db = logs_dir / "request_counts.sqlite"
    budget_providers = model_providers | {"tavily", "nimble"}
    budgets = {}
    for provider in budget_providers:
        budgets[provider] = RequestBudget(
            request_db,
            config.max_daily_requests_per_provider,
            config.provider_requests_per_second.get(provider, 0.2),
        )

    provider_budgets = ProviderBudgets(budgets)
    llm = LLMClient(config, provider_budgets)
    search = SearchService(
        SearchCache(logs_dir / "search_cache.sqlite"),
        provider_budgets,
        tavily=TavilySearch(),
        nimble=NimbleSearch(),
        fetcher=NimbleFetch(),
        cache_enabled=config.refinements.search_cache,
    )
    return config, llm, search


def main(args: Sequence[str] | None = None) -> None:
    _configure_logging()
    options = _arguments(args)
    config, llm, search = _services(options.config, options.logs_dir)
    from bot.metaculus.adapter import MetaculusAdapter  # noqa: PLC0415 -- import after load_config reads .env

    adapter = MetaculusAdapter(
        config,
        llm,
        search,
        options.logs_dir,
        update_existing=options.update,
        dry_run=options.dry_run or options.mode == "backtest",
    )
    questions = adapter.fetch_questions(options.mode, options.question_url)
    logger.info("Fetched %d questions for mode=%s", len(questions), options.mode)
    if options.mode == "backtest":
        logger.warning(
            "Backtest web research can leak post-resolution information. Results are filtered "
            "to publication dates before question open time where dates are available."
        )
        asyncio.run(adapter.backtest(questions))
        return
    results = asyncio.run(adapter.forecast_questions(questions))
    logger.info("Completed %d question(s); dry_run=%s", len(results), options.dry_run)


if __name__ == "__main__":
    main()
