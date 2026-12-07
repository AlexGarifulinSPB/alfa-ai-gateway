#!/usr/bin/env python3
from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import stat
import sys
from collections import Counter
from typing import Any, Iterator

import yaml

_MAX_LINE_BYTES = 65_536
_MAX_REGISTRY_BYTES = 4_000_000
_Z_95 = 1.96
_MIN_OBSERVATIONS = 30
_POSITIVE_LOWER_BOUND = 0.90
_NEGATIVE_UPPER_BOUND = 0.80


def journal_path() -> Path:
    return Path(os.environ.get(
        "ALFA_TASK_RESULTS_FILE",
        str(Path.home() / "alfa-ai-gateway" / "shared" / "task-results.jsonl"),
    )).expanduser()


def registry_path() -> Path:
    return Path(os.environ.get(
        "ALFA_MODEL_REGISTRY",
        str(Path.home() / "alfa-ai-gateway" / "shared" / "models.approved.yaml"),
    )).expanduser()


def read_model_names(path: Path) -> dict[str, str]:
    if not path.is_absolute():
        return {}
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError:
        return {}
    try:
        with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return {}
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
            content = stream.read(_MAX_REGISTRY_BYTES + 1)
            if len(content.encode("utf-8")) > _MAX_REGISTRY_BYTES:
                return {}
            document = yaml.safe_load(content) or {}
    except (OSError, UnicodeError, yaml.YAMLError):
        return {}
    if not isinstance(document, dict) or not isinstance(document.get("models"), list):
        return {}
    names = {}
    for model in document["models"]:
        if not isinstance(model, dict):
            continue
        model_id = model.get("id")
        display_name = model.get("display_name")
        name = (
            display_name
            if isinstance(display_name, str) and display_name
            else model.get("upstream_model")
        )
        if (
            isinstance(model_id, str) and model_id
            and isinstance(name, str) and name
        ):
            names[model_id] = name
    return names


def read_records(path: Path) -> Iterator[dict[str, Any]]:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return
    with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("journal is not regular")
        fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
        while True:
            line = stream.readline(_MAX_LINE_BYTES + 1)
            if not line:
                break
            if len(line.encode("utf-8")) > _MAX_LINE_BYTES:
                raise ValueError("journal line is too large")
            if not line.strip():
                continue
            record = json.loads(line)
            if (
                not isinstance(record, dict)
                or record.get("schema_version") != 1
                or not isinstance(record.get("model"), str)
                or not record["model"]
                or record.get("outcome") not in {"pass", "fail"}
                or not isinstance(record.get("reason"), str)
                or not record["reason"]
                or isinstance(record.get("exit_code"), bool)
                or not isinstance(record.get("exit_code"), int)
                or isinstance(record.get("duration_ms"), bool)
                or not isinstance(record.get("duration_ms"), (int, float))
                or not math.isfinite(record["duration_ms"])
                or record["duration_ms"] < 0
            ):
                raise ValueError("journal record is invalid")
            if "score" not in record:
                raise ValueError("journal score is missing")
            score = record["score"]
            if score is not None and (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not 0 <= score <= 100
            ):
                raise ValueError("journal score is invalid")
            yield record


def wilson_95(passed: int, total: int) -> dict[str, float]:
    proportion = passed / total
    z_squared = _Z_95 * _Z_95
    denominator = 1 + z_squared / total
    centre = (proportion + z_squared / (2 * total)) / denominator
    margin = _Z_95 * math.sqrt(
        proportion * (1 - proportion) / total + z_squared / (4 * total * total)
    ) / denominator
    return {
        "low": round(max(0.0, centre - margin), 6),
        "high": round(min(1.0, centre + margin), 6),
    }


def recommendation(total: int, interval: dict[str, float]) -> dict[str, Any]:
    if total < _MIN_OBSERVATIONS:
        return {
            "status": "insufficient_data",
            "action": "collect_more_observations",
            "remaining_observations": _MIN_OBSERVATIONS - total,
        }
    if interval["low"] >= _POSITIVE_LOWER_BOUND:
        action = "review_score_upward"
    elif interval["high"] < _NEGATIVE_UPPER_BOUND:
        action = "review_score_downward"
    else:
        action = "keep_current_score"
    return {
        "status": "ready_for_review",
        "action": action,
        "remaining_observations": 0,
    }


def _new_statistics() -> dict[str, Any]:
    return {
        "passed": 0,
        "failed": 0,
        "durations": [],
        "scores": [],
        "reasons": Counter(),
    }


def _observe(values: dict[str, Any], record: dict[str, Any]) -> None:
    values["passed" if record["outcome"] == "pass" else "failed"] += 1
    values["durations"].append(float(record["duration_ms"]))
    if record["score"] is not None:
        values["scores"].append(float(record["score"]))
    values["reasons"][record["reason"]] += 1


def _statistics(values: dict[str, Any]) -> dict[str, Any]:
    passed = values["passed"]
    failed = values["failed"]
    total = passed + failed
    interval = wilson_95(passed, total)
    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / total, 6),
        "wilson_95": interval,
        "average_score": round(sum(values["scores"]) / len(values["scores"]), 2) if values["scores"] else None,
        "average_duration_ms": round(sum(values["durations"]) / total, 2),
        "reasons": dict(sorted(values["reasons"].items())),
        "recommendation": recommendation(total, interval),
    }


def summarize(path: Path, registry: Path | None = None) -> dict[str, Any]:
    names = read_model_names(registry_path() if registry is None else registry)
    models: dict[str, dict[str, Any]] = {}
    by_route_tier: dict[str, dict[tuple[str | None, str | None], dict[str, Any]]] = {}
    total_records = 0
    for record in read_records(path):
        total_records += 1
        model_id = record["model"]
        model = models.setdefault(model_id, _new_statistics())
        _observe(model, record)
        context = by_route_tier.setdefault(model_id, {}).setdefault(
            (record.get("route"), record.get("tier")),
            _new_statistics(),
        )
        _observe(context, record)

    report = []
    route_tier_ready = 0
    route_tier_total = 0
    for model_id in sorted(models):
        item = {
            "model": model_id,
            "model_name": names.get(model_id),
            **_statistics(models[model_id]),
        }
        contexts = []
        for (route, tier), values in sorted(
            by_route_tier[model_id].items(),
            key=lambda entry: (entry[0][0] or "", entry[0][1] or ""),
        ):
            context = {"route": route, "tier": tier, **_statistics(values)}
            contexts.append(context)
            route_tier_total += 1
            route_tier_ready += context["recommendation"]["status"] == "ready_for_review"
        item["by_route_tier"] = contexts
        report.append(item)
    ready = sum(item["recommendation"]["status"] == "ready_for_review" for item in report)
    return {
        "records": total_records,
        "models": report,
        "calibration": {
            "minimum_observations": _MIN_OBSERVATIONS,
            "positive_lower_bound": _POSITIVE_LOWER_BOUND,
            "negative_upper_bound": _NEGATIVE_UPPER_BOUND,
            "recommendation_scope": "route_tier",
            "models_ready": ready,
            "models_insufficient": len(report) - ready,
            "route_tier_ready": route_tier_ready,
            "route_tier_insufficient": route_tier_total - route_tier_ready,
            "weights_changed": False,
            "routes_changed": False,
        },
    }


def main() -> int:
    if len(sys.argv) > 2:
        print(json.dumps({"status": "error", "reason": "invalid_journal"}, separators=(",", ":")))
        return 2
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else journal_path()
    if not path.is_absolute() or path.is_symlink():
        print(json.dumps({"status": "error", "reason": "invalid_journal"}, separators=(",", ":")))
        return 2
    try:
        document = summarize(path)
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        print(json.dumps({"status": "error", "reason": "invalid_journal"}, separators=(",", ":")))
        return 2
    print(json.dumps(document, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
