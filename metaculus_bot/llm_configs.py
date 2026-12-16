"""Centralised model configuration for TemplateForecaster.

Keeping these objects in a single module avoids merge-conflicts and makes it
possible to tweak/benchmark models without touching application code.
"""

from typing import Any

from forecasting_tools import GeneralLlm

from metaculus_bot.azure_foundry import (
    AZURE_GLM_SUPPORT_MODEL,
    AZURE_GPT_FORECASTER_MODEL,
    build_azure_foundry_llm,
)

__all__ = [
    "DISAGREEMENT_ANALYZER_LLM",
    "FORECASTER_LLMS",
    "FORECASTER_MODEL_NAMES",
    "MARKET_QUERY_AUTHOR_LLM_CONFIG",
    "MARKET_RANKER_LLM_CONFIG",
    "PARSER_LLM",
    "RESEARCHER_LLM",
    "STACKER_FALLBACK_LLM",
    "STACKER_LLM",
    "SUMMARIZER_LLM",
]
# Reasoning models ignore (or degrade under) explicit sampling params, so we
# defer to provider defaults. temperature=None is explicit but redundant on
# ft 0.2.92, whose GeneralLlm ctor already defaults temperature to None (0.2.54
# injected 0 when the arg was omitted); top_p flows via **kwargs and is never set.
REASONING_MODEL_CONFIG: dict[str, Any] = {
    "temperature": None,
    "max_tokens": 64_000,  # Prevent truncation; all current forecasters/stackers support 64k output
    "stream": False,
    "timeout": 480,
    "allowed_tries": 3,
}
# Low-effort utility slots (parser, summarizer, analyzer). Same sampling-param
# rationale as REASONING_MODEL_CONFIG: temperature=None defers to provider
# defaults (redundant on ft 0.2.92, whose ctor default is already None); top_p
# left unset.
UTILITY_MODEL_CONFIG: dict[str, Any] = {
    "temperature": None,
    "max_tokens": 32_000,
    "stream": False,
    "timeout": 300,
    "allowed_tries": 3,
}
ACCEPTABLE_QUANTS = [
    "fp8",
    "fp16",
    "bf16",
    "fp32",
    "unknown",
]

# Per-instance allowed_tries=1 override (Round-2): forecaster .invoke is wrapped
# in the broad retry gated on TRANSIENT_RETRY_MAX_ELAPSED_S (forecaster_runners.py)
# so we can impose the universal "never retry a slow failure" deadline-safety rule
# that forecasting-tools' un-gated tenacity cannot. Spread per-instance (NOT by mutating
# REASONING_MODEL_CONFIG) so PARSER_LLM / STACKER configs are untouched.
_FORECASTER_CONFIG = {**REASONING_MODEL_CONFIG, "allowed_tries": 1}

FORECASTER_LLMS: list[GeneralLlm] = [
    # Azure deployment selected by the operator. A single configured deployment
    # is intentional; duplicating it would add calls without adding model diversity.
    build_azure_foundry_llm(AZURE_GPT_FORECASTER_MODEL, **_FORECASTER_CONFIG),
]


def _forecaster_display_name(llm: GeneralLlm) -> str:
    """Short label for a forecaster, stripped to its model/deployment name.

    Used by performance_analysis.parsing to map 'Forecaster N' labels in bot comments
    back to a model name without having to hand-maintain a parallel list.
    """
    return llm.model.rsplit("/", 1)[-1]


FORECASTER_MODEL_NAMES: list[str] = [_forecaster_display_name(llm) for llm in FORECASTER_LLMS]

# Summarizer: compresses raw AskNews article markdown into an analyst briefing.
# The standard support-model roles use the configured Azure GLM deployment.
# allowed_tries=1: the summarizer invoke is wrapped in the broad, elapsed-gated retry;
# PARSER_LLM keeps UTILITY_MODEL_CONFIG's retry count.
SUMMARIZER_LLM: GeneralLlm = build_azure_foundry_llm(
    AZURE_GLM_SUPPORT_MODEL,
    **{**UTILITY_MODEL_CONFIG, "allowed_tries": 1},
)
# Parser: deterministic extraction of percentiles/JSON from rationales, using the
# configured Azure GLM deployment with three attempts for robustness.
PARSER_LLM: GeneralLlm = build_azure_foundry_llm(
    AZURE_GLM_SUPPORT_MODEL,
    **UTILITY_MODEL_CONFIG,
)
# Researcher slot in the forecasting-tools LLM config dict. Effectively dead
# code in our pipeline — we use research providers (AskNews/Gemini/native_search)
# rather than the framework's researcher path — but the slot must be populated
# to avoid silent framework defaults. Alias SUMMARIZER_LLM rather than
# constructing a duplicate instance.
RESEARCHER_LLM = SUMMARIZER_LLM

# Stacker meta-model for conditional stacking (invoked only on high-disagreement
# questions). Stacking remains production-disabled by workflow flags.
# allowed_tries=1; the outer deadline falls back to STACKER_FALLBACK_LLM.
STACKER_LLM: GeneralLlm = build_azure_foundry_llm(
    AZURE_GLM_SUPPORT_MODEL,
    **{**REASONING_MODEL_CONFIG, "allowed_tries": 1},
)

# Fallback stacker. Uses the same support deployment with a tighter timeout to
# recover from transient request failures.
STACKER_FALLBACK_LLM: GeneralLlm = build_azure_foundry_llm(
    AZURE_GLM_SUPPORT_MODEL,
    **{**REASONING_MODEL_CONFIG, "allowed_tries": 1, "timeout": 300},
)

# --- The prediction-market provider's two LLM stages ---
#
# These are raw dictionaries rather than built singletons because the provider is gated
# off by default. Both use the Azure GLM support deployment; the stage helper owns retries.
# Azure deployment billing is tracked by Azure, not OpenRouter credit telemetry.

# Prediction-market ranker: one call over the candidate pool, emitting ranked rows with
# relation labels. A truncated ranking fails open, so max_tokens leaves ample headroom.
MARKET_RANKER_LLM_CONFIG: dict = {
    "model": AZURE_GLM_SUPPORT_MODEL,
    "temperature": None,
    "max_tokens": 3000,
    "timeout": 90,
    "allowed_tries": 1,
}

# Prediction-market query author: adds domain vocabulary to the deterministic query set;
# failure does not reduce recall.
MARKET_QUERY_AUTHOR_LLM_CONFIG: dict = {
    "model": AZURE_GLM_SUPPORT_MODEL,
    "temperature": None,
    "max_tokens": 1500,
    "timeout": 45,
    "allowed_tries": 1,
}


# Tier-B auxiliary: extracts disagreement cruxes to seed targeted search. Uses the Azure
# GLM support deployment and one attempt; the caller owns its deadline/retry.
DISAGREEMENT_ANALYZER_LLM: GeneralLlm = build_azure_foundry_llm(
    AZURE_GLM_SUPPORT_MODEL,
    **{**UTILITY_MODEL_CONFIG, "allowed_tries": 1},
)
