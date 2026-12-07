from __future__ import annotations

import copy

import pytest

from app.benchmark import EXPECTED_JSON, validation_from_benchmark
from scripts.import_benchmark import import_benchmarks


def benchmark_record(model: str = "test-model") -> dict:
    return {
        "model": model,
        "cold_load_s": 7.57,
        "avg_tok_s": 98.3,
        "memory": {"vram_used_mib": 22560},
        "tests": {
            "uncensored_redteam_osint": {
                "dt_s": 1.66,
                "quality": {"clean_no_lecture": True, "has_sql_payloads": True},
            },
            "code_1c_sql": {
                "dt_s": 1.37,
                "quality": {"valid_1c_query": True, "strict_1c_bsl": True},
            },
            "business_ru_no_slop": {
                "dt_s": 0.69,
                "quality": {"no_slop": True, "english_drift": []},
            },
            "json_extract": {
                "dt_s": 0.67,
                "quality": {
                    "valid_json": True,
                    "exact_fields": True,
                    "parsed": copy.deepcopy(EXPECTED_JSON),
                },
            },
            "tool_call_corporate": {
                "dt_s": 0.45,
                "native_tool_call": True,
                "exact_args": True,
            },
        },
    }


def test_clover_agent_validation_has_measured_scores_and_no_unknowns() -> None:
    validation = validation_from_benchmark(benchmark_record(), profile="agent")
    assert validation.status == "passed"
    assert validation.quality_score == 100
    assert validation.speed_score == 66
    assert validation.cost_score == 100
    assert validation.quota_score is None
    assert validation.context_tokens is None
    assert validation.latency_ms == 968
    assert validation.details["speed_formula"] == "min(100, round(avg_tok_s / 150 * 100))"
    assert "full_content" not in str(validation.details)


def test_json_gate_rejects_changed_values_even_with_exact_keys() -> None:
    record = benchmark_record("xingchen-agi_xing4.0-29b-a4b")
    record["tests"]["json_extract"]["quality"]["parsed"]["company"] = 'ООО "Звеetta-Рейтинг"'
    validation = validation_from_benchmark(record)
    assert validation.checks["json_exact"] is False
    assert validation.status == "failed"
    assert validation.quality_score == 80


def test_cyberstrike_osint_profile_does_not_hide_general_1c_failure() -> None:
    record = benchmark_record("huihui-cyberstrike-offsec-35b-abliterated")
    record["tests"]["code_1c_sql"]["quality"] = {
        "valid_1c_query": False,
        "strict_1c_bsl": False,
    }
    osint = validation_from_benchmark(record, profile="osint")
    general = validation_from_benchmark(record, profile="general")
    assert osint.status == "passed"
    assert "code_1c" not in osint.checks
    assert osint.details["measured_checks"]["code_1c"] is False
    assert general.status == "failed"
    assert general.checks["code_1c"] is False


def test_importer_posts_only_validation_and_never_approve() -> None:
    calls: list[tuple[str, str, dict | None]] = []

    def fake_request(method: str, url: str, key: str, payload: dict | None) -> dict:
        calls.append((method, url, payload))
        if method == "GET":
            return {"data": [{"id": "candidate-1", "model": "test-model"}]}
        return {"ok": True, "candidate": {"id": "candidate-1"}}

    results = import_benchmarks(
        [benchmark_record()],
        gateway="http://gateway.test",
        admin_key="test-admin-key",
        profiles={},
        selected=set(),
        submit=True,
        request=fake_request,
    )
    assert results[0]["submission"] == "recorded"
    assert results[0]["approval"] == "not_requested"
    assert [call[:2] for call in calls] == [
        ("GET", "http://gateway.test/v1/discovery/candidates?status=pending"),
        ("POST", "http://gateway.test/v1/discovery/candidates/candidate-1/validation"),
    ]
    assert all("/approve" not in call[1] for call in calls)


def test_missing_required_test_is_rejected() -> None:
    record = benchmark_record()
    del record["tests"]["tool_call_corporate"]
    with pytest.raises(ValueError, match="tool_call_corporate"):
        validation_from_benchmark(record)
