from __future__ import annotations

import math
from typing import Any

from .registry import ModelDefinition

WEIGHTS = {
    "quality_adequacy": 0.50,
    "cost": 0.20,
    "speed": 0.15,
    "quota": 0.10,
    "priority": 0.05,
}
REQUIRED_QUALITY = {
    "tier1_local": 10,
    "tier2_junior": 40,
    "tier3_middle": 70,
    "tier4_senior": 80,
}


def estimate_tokens(prompt: str, output_tokens: int) -> dict[str, Any]:
    # A transparent rough estimate, not a provider-specific tokenizer.
    input_tokens = max(1, math.ceil(len(prompt) / 4))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "method": "ceil(prompt_characters / 4); configured output limit; not a tokenizer",
    }


def score_model(
    model: ModelDefinition,
    *,
    tier: str,
    tokens: dict[str, Any],
) -> dict[str, Any]:
    required = REQUIRED_QUALITY[tier]
    adequacy = min(100.0, model.quality_score * 100.0 / required)
    quota = model.quota_score if model.quota_score is not None else 50
    priority = max(0, 100 - model.priority)
    components = {
        "quality_adequacy": round(adequacy, 2),
        "cost": model.cost_score,
        "speed": model.speed_score,
        "quota": quota,
        "priority": priority,
    }
    total = sum(components[name] * weight for name, weight in WEIGHTS.items())
    input_price = model.input_cost_per_million
    output_price = model.output_cost_per_million
    estimated_cost = None
    if input_price is not None and output_price is not None:
        estimated_cost = (
            tokens["input_tokens"] * input_price + tokens["output_tokens"] * output_price
        ) / 1_000_000
    return {
        "model_id": model.id,
        "upstream_model": model.upstream_model,
        "matrix_slot": model.matrix_slot,
        "eligible": model.quality_score >= required,
        "score": round(total, 2),
        "components": components,
        "weighted_contributions": {
            name: round(components[name] * weight, 2) for name, weight in WEIGHTS.items()
        },
        "quality": {"configured": model.quality_score, "required": required},
        "quota_known": model.quota_score is not None,
        "cost_model": model.cost_model,
        "estimated_cost_usd": None if estimated_cost is None else round(estimated_cost, 8),
        "pricing_configured": estimated_cost is not None,
        "context_tokens": model.context_tokens,
        "context_sufficient": model.context_tokens is None or tokens["input_tokens"] <= model.context_tokens,
    }


def calculation_contract(tier: str, tokens: dict[str, Any]) -> dict[str, Any]:
    return {
        "score_basis": "configured operational heuristics, not a benchmark or guaranteed quality",
        "required_quality": REQUIRED_QUALITY[tier],
        "weights": WEIGHTS,
        "formula": "score = 0.50*quality_adequacy + 0.20*cost + 0.15*speed + 0.10*quota + 0.05*priority",
        "quality_adequacy": "min(100, model_quality * 100 / required_quality)",
        "unknown_quota": "neutral 50; quota_known=false",
        "priority": "max(0, 100 - configured_priority)",
        "cost": "estimated only when both per-million token prices are configured; subscription CLI reports marginal USD 0",
        "tokens": tokens,
    }
