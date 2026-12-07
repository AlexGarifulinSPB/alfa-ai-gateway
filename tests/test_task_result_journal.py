from __future__ import annotations

"""Given/When/Then-сценарии журнала фактических результатов.

Given принятая файловая задача, When Claude и guard завершились с кодом 0,
Then журнал содержит PASS, модель и score, но не prompt, пути или содержимое.

Given отклонённая guard задача, When группа восстановлена,
Then журнал содержит FAIL с причиной guard_rejected и исходный код 3.

Given несколько записей разных моделей, When запрошена сводка,
Then рассчитываются pass rate и Wilson 95 %, а веса и маршруты не изменяются.

Given повреждённая JSONL-строка, When строится сводка,
Then она отклоняется с кодом 2 без выдачи частичной статистики.
"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "adapters" / "claude-code" / "summarize_task_results.py"


def test_summary_calculates_observed_pass_rates_without_reconfiguration(tmp_path: Path) -> None:
    journal = tmp_path / "results.jsonl"
    records = [
        {"schema_version": 1, "model": "auto-a", "outcome": "pass", "reason": "accepted", "exit_code": 0, "duration_ms": 100, "score": 80, "route": "local-write", "tier": "tier3_middle"},
        {"schema_version": 1, "model": "auto-a", "outcome": "pass", "reason": "accepted", "exit_code": 0, "duration_ms": 300, "score": 90, "route": "local-write", "tier": "tier3_middle"},
        {"schema_version": 1, "model": "auto-a", "outcome": "fail", "reason": "guard_rejected", "exit_code": 3, "duration_ms": 200, "score": 70, "route": "local-write", "tier": "tier3_middle"},
        {"schema_version": 1, "model": "auto-b", "outcome": "fail", "reason": "claude_failed", "exit_code": 17, "duration_ms": 50, "score": None, "route": None, "tier": None},
    ]
    journal.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    result = subprocess.run([sys.executable, str(SUMMARY), str(journal)], capture_output=True, text=True, check=False)
    assert result.returncode == 0
    assert result.stderr == ""
    document = json.loads(result.stdout)
    assert document["records"] == 4
    assert document["calibration"] == {
        "minimum_observations": 30,
        "positive_lower_bound": 0.9,
        "negative_upper_bound": 0.8,
        "recommendation_scope": "route_tier",
        "models_ready": 0,
        "models_insufficient": 2,
        "route_tier_ready": 0,
        "route_tier_insufficient": 2,
        "weights_changed": False,
        "routes_changed": False,
    }
    first = document["models"][0]
    assert first["model"] == "auto-a"
    assert first["total"] == 3
    assert first["passed"] == 2
    assert first["failed"] == 1
    assert first["pass_rate"] == round(2 / 3, 6)
    assert first["average_score"] == 80
    assert first["average_duration_ms"] == 200
    assert first["reasons"] == {"accepted": 2, "guard_rejected": 1}
    n = 3
    proportion = 2 / 3
    z = 1.96
    denominator = 1 + z * z / n
    centre = (proportion + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / n + z * z / (4 * n * n)) / denominator
    assert first["wilson_95"]["low"] == round(max(0, centre - margin), 6)
    assert first["wilson_95"]["high"] == round(min(1, centre + margin), 6)
    assert len(first["by_route_tier"]) == 1
    context = first["by_route_tier"][0]
    assert context["route"] == "local-write"
    assert context["tier"] == "tier3_middle"
    assert context["total"] == 3
    assert context["wilson_95"] == first["wilson_95"]
    assert context["recommendation"]["remaining_observations"] == 27
    second = document["models"][1]
    assert second["model"] == "auto-b"
    assert second["average_score"] is None
    assert second["by_route_tier"][0]["route"] is None
    assert second["by_route_tier"][0]["tier"] is None


def test_summary_rejects_malformed_journal(tmp_path: Path) -> None:
    journal = tmp_path / "results.jsonl"
    journal.write_text('{"schema_version":1,"model":"auto-a"}\nnot-json\n', encoding="utf-8")
    result = subprocess.run([sys.executable, str(SUMMARY), str(journal)], capture_output=True, text=True, check=False)
    assert result.returncode == 2
    assert result.stderr == ""
    assert json.loads(result.stdout) == {"status": "error", "reason": "invalid_journal"}


def test_summary_requires_thirty_observations_for_score_recommendations(tmp_path: Path) -> None:
    """Given threshold samples, When summarizing, Then only statistically ready models get review advice."""
    journal = tmp_path / "thresholds.jsonl"
    records = []
    for model, passed, total in (
        ("auto-positive", 40, 40),
        ("auto-negative", 0, 30),
        ("auto-hold", 27, 30),
        ("auto-learning", 2, 2),
    ):
        for index in range(total):
            outcome = "pass" if index < passed else "fail"
            records.append({
                "schema_version": 1,
                "model": model,
                "outcome": outcome,
                "reason": "accepted" if outcome == "pass" else "guard_rejected",
                "exit_code": 0 if outcome == "pass" else 3,
                "duration_ms": 100,
                "score": 85,
                "route": "local-write",
                "tier": "tier3_middle",
            })
    journal.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    result = subprocess.run([sys.executable, str(SUMMARY), str(journal)], capture_output=True, text=True, check=False)
    assert result.returncode == 0
    document = json.loads(result.stdout)
    assert document["calibration"] == {
        "minimum_observations": 30,
        "positive_lower_bound": 0.9,
        "negative_upper_bound": 0.8,
        "recommendation_scope": "route_tier",
        "models_ready": 3,
        "models_insufficient": 1,
        "route_tier_ready": 3,
        "route_tier_insufficient": 1,
        "weights_changed": False,
        "routes_changed": False,
    }
    models = {item["model"]: item for item in document["models"]}
    assert models["auto-learning"]["recommendation"] == {
        "status": "insufficient_data",
        "action": "collect_more_observations",
        "remaining_observations": 28,
    }
    assert models["auto-positive"]["recommendation"] == {
        "status": "ready_for_review",
        "action": "review_score_upward",
        "remaining_observations": 0,
    }
    assert models["auto-negative"]["recommendation"] == {
        "status": "ready_for_review",
        "action": "review_score_downward",
        "remaining_observations": 0,
    }
    assert models["auto-hold"]["recommendation"] == {
        "status": "ready_for_review",
        "action": "keep_current_score",
        "remaining_observations": 0,
    }


def test_summary_separates_route_tier_recommendations(tmp_path: Path) -> None:
    """Given mixed contexts, When summarizing, Then each route and tier has independent advice."""
    journal = tmp_path / "contexts.jsonl"
    records = []
    for route, tier, passed, total in (
        ("local-write", "tier3_middle", 40, 40),
        ("local-read", "tier1_strong", 0, 30),
        ("local-write", "tier2_small", 2, 2),
    ):
        for index in range(total):
            outcome = "pass" if index < passed else "fail"
            records.append({
                "schema_version": 1,
                "model": "auto-split",
                "outcome": outcome,
                "reason": "accepted" if outcome == "pass" else "guard_rejected",
                "exit_code": 0 if outcome == "pass" else 3,
                "duration_ms": 100,
                "score": 85,
                "route": route,
                "tier": tier,
            })
    journal.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    result = subprocess.run([sys.executable, str(SUMMARY), str(journal)], capture_output=True, text=True, check=False)
    assert result.returncode == 0
    document = json.loads(result.stdout)
    assert document["records"] == 72
    assert document["calibration"]["models_ready"] == 1
    assert document["calibration"]["route_tier_ready"] == 2
    assert document["calibration"]["route_tier_insufficient"] == 1
    assert document["calibration"]["weights_changed"] is False
    assert document["calibration"]["routes_changed"] is False
    model = document["models"][0]
    assert model["model"] == "auto-split"
    assert model["total"] == 72
    assert model["passed"] == 42
    assert model["failed"] == 30
    contexts = {(item["route"], item["tier"]): item for item in model["by_route_tier"]}
    assert len(contexts) == 3
    positive = contexts[("local-write", "tier3_middle")]
    assert positive["total"] == 40
    assert positive["passed"] == 40
    assert positive["recommendation"]["action"] == "review_score_upward"
    negative = contexts[("local-read", "tier1_strong")]
    assert negative["total"] == 30
    assert negative["failed"] == 30
    assert negative["recommendation"]["action"] == "review_score_downward"
    learning = contexts[("local-write", "tier2_small")]
    assert learning["total"] == 2
    assert learning["recommendation"] == {
        "status": "insufficient_data",
        "action": "collect_more_observations",
        "remaining_observations": 28,
    }


def test_summary_adds_registry_names_without_changing_identifiers(tmp_path: Path) -> None:
    """Given an approved registry, When summarizing, Then ids stay stable and names resolve read-only."""
    journal = tmp_path / "named-results.jsonl"
    records = [
        {
            "schema_version": 1,
            "model": model,
            "outcome": "pass",
            "reason": "accepted",
            "exit_code": 0,
            "duration_ms": 100,
            "score": 85,
            "route": "local-write",
            "tier": "tier3_middle",
        }
        for model in ("auto-known", "auto-fallback", "auto-unknown")
    ]
    journal.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    registry = tmp_path / "models.approved.yaml"
    registry.write_text(
        "models:\n"
        "- id: auto-known\n"
        "  upstream_model: huihui-gemma-4-26b-a4b-it-qat-unquantized-abliterated\n"
        "  display_name: Gemma 26B Vision\n"
        "- id: auto-fallback\n"
        "  upstream_model: gemma-4-12b-it-qat\n",
        encoding="utf-8",
    )
    original_journal = journal.read_bytes()
    original_registry = registry.read_bytes()
    environment = os.environ.copy()
    environment["ALFA_MODEL_REGISTRY"] = str(registry)
    result = subprocess.run(
        [sys.executable, str(SUMMARY), str(journal)],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert result.returncode == 0
    document = json.loads(result.stdout)
    models = {item["model"]: item for item in document["models"]}
    assert models["auto-known"]["model_name"] == "Gemma 26B Vision"
    assert models["auto-fallback"]["model_name"] == "gemma-4-12b-it-qat"
    assert models["auto-unknown"]["model_name"] is None
    assert journal.read_bytes() == original_journal
    assert registry.read_bytes() == original_registry

    environment["ALFA_MODEL_REGISTRY"] = str(tmp_path / "missing-registry.yaml")
    result = subprocess.run(
        [sys.executable, str(SUMMARY), str(journal)],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert result.returncode == 0
    document = json.loads(result.stdout)
    assert [item["model_name"] for item in document["models"]] == [None, None, None]
