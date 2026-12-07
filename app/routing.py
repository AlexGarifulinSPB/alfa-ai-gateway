from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import GatewayError
from .model_router import route_task
from .registry import ModelDefinition, Registry
from .scoring import REQUIRED_QUALITY, calculation_contract, estimate_tokens, score_model

_VIRTUAL_ALIASES = {"auto", "private"}


@dataclass(frozen=True)
class RoutingEvaluation:
    candidates: list[ModelDefinition]
    report: dict[str, Any]
    scores: dict[str, float]


class Router:
    def __init__(self, registry: Registry) -> None:
        self.registry = registry

    def candidates(
        self,
        requested: str,
        capability: str,
        *,
        personal_data: bool,
        prompt: str,
    ) -> list[ModelDefinition]:
        return self.evaluate(
            requested, capability, personal_data=personal_data, prompt=prompt,
        ).candidates

    def evaluate(
        self,
        requested: str,
        capability: str,
        *,
        personal_data: bool,
        prompt: str,
        max_output_tokens: int = 1024,
        file_write: bool = False,
        include_disabled: bool = False,
    ) -> RoutingEvaluation:
        file_write = file_write or requested == "local-write"
        private_route = personal_data or requested == "private"
        decision = route_task(prompt)
        tier = "tier1_local" if private_route else decision["tier"]
        tokens = estimate_tokens(prompt, max_output_tokens)
        task = {
            "tier": tier,
            "effort": "low" if private_route else decision["effort"],
            "reason": "Personal data requires an approved local route" if private_route else decision["reason"],
            "personal_data": private_route,
            "file_write": file_write,
        }
        if requested not in _VIRTUAL_ALIASES and requested not in self.registry.aliases:
            model = self.registry.get_enabled(requested)
            if model is None:
                raise GatewayError(404, "model_not_found", "The requested model is not available")
            self._check_capability(model, capability)
            self._check_personal_data(model, personal_data)
            if file_write and not model.file_write_allowed:
                raise GatewayError(400, "file_write_not_allowed", f"Model {model.id} is not approved for calibrated file-write tasks")
            report = {
                "mode": "explicit",
                "requested_model": requested,
                "selected_model": model.id,
                "task": task,
                "calculation": calculation_contract(tier, tokens),
                "candidates": [{"model_id": model.id, "score": None, "selection_reason": "explicitly_requested"}],
                "excluded": [],
            }
            return RoutingEvaluation([model], report, {})

        allowed_ids: set[str] | None = None
        if requested != "auto":
            order = self.registry.aliases.get(requested, [])
            if requested == "private" and not order:
                order = [model.id for model in self.registry.enabled_models]
            allowed_ids = set(order)
        source = self.registry.models if include_disabled else self.registry.enabled_models
        eligible: list[tuple[ModelDefinition, dict[str, Any]]] = []
        excluded: list[dict[str, Any]] = []
        for model in source:
            reasons: list[str] = []
            if not model.enabled:
                reasons.append("disabled")
            if capability not in model.capabilities:
                reasons.append("capability_not_supported")
            if private_route and not model.personal_data_allowed:
                reasons.append("personal_data_forbidden")
            if allowed_ids is not None and model.id not in allowed_ids:
                reasons.append("not_in_requested_alias")
            if file_write and not model.file_write_allowed:
                reasons.append("file_write_not_allowed")
            scored = score_model(model, tier=tier, tokens=tokens)
            if model.quality_score < REQUIRED_QUALITY[tier]:
                reasons.append("quality_below_required")
            if not scored["context_sufficient"]:
                reasons.append("context_too_small")
            if reasons:
                excluded.append({"model_id": model.id, "reasons": reasons, "score": scored["score"]})
            else:
                eligible.append((model, scored))
        eligible.sort(key=lambda item: (-item[1]["score"], item[0].priority, item[0].id))
        if not eligible:
            raise GatewayError(
                503,
                "no_eligible_model",
                "No healthy model satisfies the request policy",
            )
        candidates = [model for model, _ in eligible]
        ranked = []
        for rank, (model, scored) in enumerate(eligible, start=1):
            ranked.append({"rank": rank, **scored})
        report = {
            "mode": "auto" if requested in _VIRTUAL_ALIASES else "alias",
            "requested_model": requested,
            "selected_model": candidates[0].id,
            "task": task,
            "calculation": calculation_contract(tier, tokens),
            "candidates": ranked,
            "excluded": excluded,
        }
        return RoutingEvaluation(
            candidates,
            report,
            {model.id: scored["score"] for model, scored in eligible},
        )

    @staticmethod
    def _check_capability(model: ModelDefinition, capability: str) -> None:
        if capability not in model.capabilities:
            raise GatewayError(400, "capability_not_supported", f"Model {model.id} does not support {capability}")

    @staticmethod
    def _check_personal_data(model: ModelDefinition, personal_data: bool) -> None:
        if personal_data and not model.personal_data_allowed:
            raise GatewayError(
                403,
                "personal_data_forbidden",
                "The requested model is not approved for personal data",
            )
