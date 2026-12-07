#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Единый 4-уровневый автопереключатель моделей и субагентов (4-Tier Auto Model & Subagent Router).

Анализирует текст задачи, роль субагента и контекст, автоматически выбирая:
- Уровень сложности (Tier 1 Local -> Tier 2 Junior -> Tier 3 Middle -> Tier 4 Senior Architecture)
- Конкретную модель для каждого контура (Claude API / Claude Code, OpenAI Codex, Moonshot Kimi, Antigravity, Local Cluster)
- Подходящего профильного субагента (если субагент не указан явно)

Использование из CLI:
  python "/workspace/project" --prompt "Спроектируй архитектуру миграции БД"
  python "/workspace/project" --prompt "Найди все файлы конфигов" --subagent Explore
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any

# Tier 4 — Старшие архитектурные роли (Sonnet 5.5; Opus и Fable только по слову владельца / GPT-6 Sol high / Kimi K3.1 Pro / Gemini Pro)
ARCHITECT_ROLES = {
    "architect", "crew-architect", "mig-solution-architect", "web-architect",
    "aud-lead", "aud-redteam", "aud-postmortem",
    "llm-lead", "res-lead", "fin-cfo", "fin-decision",
    "web-strateg", "smm-brand-strategist", "Plan",
}

# Tier 2 — Младшие быстрые роли (Haiku 5.5 / GPT-6 Luna low / Kimi K2.6 / Gemini Flash)
JUNIOR_ROLES = {
    "Explore", "worker", "executor",
    "aud-scout", "aud-metrics",
    "cos-scout", "cos-intake", "cos-capture", "cos-mail", "cos-courier", "cos-tasks",
    "lei-scout", "lei-intake", "lei-logistics", "lei-courier", "lei-monitor",
    "mon-observer", "mon-operator", "mon-duty-reporter",
    "mtg-intake", "mtg-normalizer", "mtg-tracker", "mtg-courier", "mtg-reporter", "mtg-transcriber",
    "res-intake", "res-screener", "res-fieldops",
    "net-inventory", "llm-telemetry",
    "fin-collector", "fin-normalizer", "fin-reconciler",
    "ops-courier", "ops-intake", "ops-monitor",
    "smm-scout", "smm-scheduler", "smm-metrics",
    "web-scout", "web-proofreader",
}

ARCHITECT_RE = re.compile(
    r"(?i)\b(architect|architecture|system\s+design|red\s*team|trade-?offs?|postmortem|root\s+cause|security\s+audit)\b"
    r"|(архитектур|спроектир|системн\w*\s+дизайн|межсистемн|сложн\w*\s+развилк|редтим|redteam|"
    r"корнев\w*\s+причин|миграци\w*\s+бд|стратеги\w*\s+безопасност|главн\w*\s+архитектор)",
)

CREATIVE_RE = re.compile(
    r"(?i)\b(storytelling|brand\s+voice|creative\s+copy|copywriting)\b"
    r"|(креативн\w*\s+текст|сторителлинг|художественн\w*|бренд-войс|рекламн\w*\s+пост)",
)

PDN_RU_RE = re.compile(
    r"(?i)\b(пдн|снилс|152-фз)\b"
    r"|(персональн\w*\s+данн|паспортн\w*\s+данн|сыр\w*\s+пдн|лог\w*\s+клиент\w*\s+с\s+(?:фио|инн|телефон))",
)

LOCAL_LLM_RE = re.compile(
    r"(?i)\b(classify|extract\s+fields|summari[sz]e\s+log|condense|draft\s+reply|parse\s+requisites)\b"
    r"|(классифицир|извлек\w*\s+пол|извлек\w*\s+реквизит|выжимк|суммариз|сократ\w*\s+лог|черновик\s+ответ|триаж)",
)

SIMPLE_MECH_RE = re.compile(
    r"(?i)\b(find|search|locate|list|read|fetch|collect|gather|inventory|count|diff|compare|transcribe|rename|check\s+status|ping)\b"
    r"|(найти|найди|найт|где\s+лежит|поиск|искать|списо|прочита|собра|инвентар|посчита|сравни|"
    r"транскриб|переимен|провер\w*\s+статус|провер\w*\s+доступн|пинг|прост\w*\s+работ)",
)

DEV_REASON_RE = re.compile(
    r"(?i)\b(fix|build|write|implement|review|verify|diagnose|debug|audit|refactor|analy[sz]e|investigate|pytest|vitest|playwright)\b"
    r"|(почин|исправ|написа|разработ|реализ|отлад|дебаг|аудит|анализ|рефактор|автотест|код-ревью)",
)


def recommend_subagent(prompt: str, tier: str) -> dict[str, str]:
    """Подбирает оптимального субагента в Claude Code и Codex по смыслу задачи."""
    text = (prompt or "").strip().lower()
    if tier == "tier4_senior":
        if re.search(r"(безопасност|уязвимост|red\s*team|редтим|аудит)", text):
            return {"claude_subagent": "aud-redteam", "codex_subagent": "architect"}
        if re.search(r"(1с|миграц|обмен|ут11|унф|розниц)", text):
            return {"claude_subagent": "mig-solution-architect", "codex_subagent": "architect"}
        if re.search(r"(сайт|портал|дашборд|ui|ux|веб)", text):
            return {"claude_subagent": "web-architect", "codex_subagent": "architect"}
        if re.search(r"(финанс|бюджет|p&l|марж|cfo)", text):
            return {"claude_subagent": "fin-cfo", "codex_subagent": "architect"}
        return {"claude_subagent": "crew-architect", "codex_subagent": "architect"}

    if tier in ("tier1_local", "tier2_junior"):
        if re.search(r"(найди|найти|где\s+лежит|поиск|файл|find|search|grep)", text):
            return {"claude_subagent": "Explore", "codex_subagent": "executor"}
        if re.search(r"(сеть|роутер|ip|пинг|netbird|wireguard|keenetic)", text):
            return {"claude_subagent": "net-inventory", "codex_subagent": "executor"}
        if re.search(r"(мониторинг|zabbix|алерт|статус\s+сервер)", text):
            return {"claude_subagent": "mon-observer", "codex_subagent": "executor"}
        return {"claude_subagent": "worker", "codex_subagent": "executor"}

    # Tier 3 — Middle engineering
    return {"claude_subagent": "general-purpose", "codex_subagent": "main"}


def route_task(prompt: str, subagent_type: str = "", description: str = "") -> dict[str, Any]:
    """Возвращает полное решение автопереключателя по задаче и субагенту."""
    st = (subagent_type or "").strip()
    desc = (description or "").strip()
    full_text = f"{desc}\n{prompt}".strip()
    short_probe = desc or (prompt or "")[:500]

    is_Junior_suffix = any(
        st.endswith(suf)
        for suf in (
            "-scout", "-intake", "-capture", "-mail", "-courier",
            "-metrics", "-logistics", "-observer", "-operator",
            "-duty-reporter", "-tracker", "-normalizer", "-transcriber",
            "-screener", "-proofreader", "-support", "-tech-writer",
        )
    )

    pdn_hard_gate = bool(PDN_RU_RE.search(full_text))

    # 0. Hard Gate ПДн РФ (152-ФЗ) — только суверенный локальный кластер Gemma 4 26B (№17)
    if pdn_hard_gate:
        tier = "tier1_local"
        reason = "ПДн РФ / персональные данные -> жёсткий запрет внешних облаков, только локальный кластер Gemma 4 26B (№17)"
        models = {
            "claude_code": None,
            "claude_api": None,
            "codex": None,
            "codex_effort": None,
            "kimi": None,
            "antigravity": None,
            "local": "local-llm-node (gemma-4-26b-a4b)",
        }
        server_targets = {
            "local_cluster": "infra-host / app-node infra-host via infra-host / app-node infra-host (:4000)",
            "pdn_policy": "mandatory_local_only_via_ask_py_private",
        }
    # 1. Tier 4 — Senior Architecture
    elif st in ARCHITECT_ROLES or ARCHITECT_RE.search(full_text):
        tier = "tier4_senior"
        reason = "Архитектура / системный дизайн / Red Team / критический разбор"
        models = {
            "claude_code": "sonnet",
            "claude_api": "claude-sonnet-5-5",
            "codex": "gpt-6-sol",
            "codex_effort": "high",
            "kimi": "kimi-k3.1-pro",
            "antigravity": "gemini-4-carbon-high",
            "antigravity_ui": "claude-opus-5-5-medium",
            "local": None,
        }
        server_targets = {
            "claude_codex_vm": "infra-host / app-node ai-workspace (127.0.0.1, ssh app-node-codex)",
            "kimi_build_ct": "infra-host / app-node magitrickle-dev (t3-kimi-acp.service)",
            "pdn_policy": "forbidden_in_cloud_use_local_llm_gemma4_26b",
        }
    # 2. Tier 1 — Local Cluster (Gemma 4 26B on app-node infra-host / app-node infra-host)
    elif LOCAL_LLM_RE.search(full_text) and not DEV_REASON_RE.search(full_text):
        tier = "tier1_local"
        reason = "Извлечение полей / классификация / сжатие логов / черновик -> бесплатный локальный кластер"
        models = {
            "claude_code": "haiku",
            "claude_api": "claude-haiku-5-5",
            "codex": "gpt-6-luna",
            "codex_effort": "low",
            "kimi": "kimi-k2.6",
            "antigravity": "gemini-3.8-flash-medium",
            "local": "local-llm-node (gemma-4-26b-a4b)",
        }
        server_targets = {
            "local_cluster": "infra-host / app-node infra-host via infra-host / app-node infra-host (:4000)",
            "pdn_policy": "allowed_only_here_via_ask_py_private",
        }
    # 3. Tier 2 — Junior Fast Cloud
    elif (
        st == "Explore"
        or ((st in JUNIOR_ROLES or is_Junior_suffix) and not DEV_REASON_RE.search(short_probe))
        or (SIMPLE_MECH_RE.search(short_probe) and not DEV_REASON_RE.search(short_probe))
    ):
        tier = "tier2_junior"
        reason = "Поиск / разведка / проверка статуса / простая механическая задача -> младшая быстрая модель"
        models = {
            "claude_code": "haiku",
            "claude_api": "claude-haiku-5-5",
            "codex": "gpt-6-luna",
            "codex_effort": "low",
            "kimi": "kimi-k2.6",
            "antigravity": "gemini-3.8-flash-medium",
            "local": None,
        }
        server_targets = {
            "claude_codex_vm": "infra-host / app-node ai-workspace (127.0.0.1)",
            "sweep_ct": "infra-host / app-node infra-host (alfa-sweep)",
            "pdn_policy": "forbidden_in_cloud_use_local_llm_gemma4_26b",
        }
    # 4. Tier 3 — Middle Engineering / Creative
    else:
        tier = "tier3_middle"
        is_creative = bool(CREATIVE_RE.search(full_text))
        reason = (
            "Креатив / бренд-текст -> средняя профильная модель"
            if is_creative
            else "Стандартная разработка / отладка / автотесты / аналитика -> средняя инженерная модель"
        )
        models = {
            "claude_code": "sonnet",
            "claude_api": "claude-sonnet-5-5",
            "codex": "gpt-6-sol",
            "codex_effort": "medium",
            "kimi": "kimi-k2.7-code",
            "kimi_server_acp": "kimi-code/kimi-for-coding (app-node)",
            "antigravity": "gemini-4-argon-medium",
            "antigravity_ui": "claude-sonnet-5-5-medium",
            "local": None,
        }
        server_targets = {
            "claude_codex_vm": "infra-host / app-node ai-workspace (127.0.0.1, /usr/bin/claude + /usr/local/bin/codex + dev1c-cli-gate)",
            "kimi_build_ct": "infra-host / app-node magitrickle-dev (t3-kimi-acp.service)",
            "pdn_policy": "forbidden_in_cloud_use_local_llm_gemma4_26b",
        }

    subagents = recommend_subagent(full_text, tier)
    if st:
        subagents["requested_subagent"] = st

    effort_map = {
        "tier1_local": "low",
        "tier2_junior": "low",
        "tier3_middle": "medium",
        "tier4_senior": "high",
    }
    cascade_plan = {
        "step1_ponytail": 'python "/workspace/project" --search "<ключевое_слово>"',
        "step2_gherkin": "Сформулировать 3-5 сценариев Given / When / Then до написания кода",
        "step3_execute": {
            "tier": tier,
            "effort": effort_map.get(tier, "medium"),
            "primary_worker": models["codex"] if tier != "tier1_local" else models["local"],
        },
        "step4_verify_gate": 'python "/workspace/project" --compile <files> --repo <repo>',
        "step5_escalate_if_failed_twice": {
            "escalate_to_tier": "tier4_senior",
            "escalate_models": {
                "claude_code": "sonnet",
                "codex": "gpt-6-sol (high)",
                "kimi": "kimi-k3.1-pro",
                "antigravity": "gemini-4-carbon-high",
            },
            "context_rule": "Передавать только Gherkin-спеку, diff и последние 25 строк traceback (без полных файлов).",
        },
    }

    return {
        "tier": tier,
        "effort": effort_map.get(tier, "medium"),
        "pdn_hard_gate": pdn_hard_gate,
        "reason": reason,
        "models": models,
        "server_targets": server_targets,
        "subagents": subagents,
        "use_local_first": tier == "tier1_local",
        "cascade": cascade_plan,
        "matrix_ref": "/workspace/project",
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Единый 4-уровневый автопереключатель моделей и субагентов")
    parser.add_argument("--prompt", required=True, help="Текст задачи")
    parser.add_argument("--subagent", default="", help="Тип субагента (опционально)")
    parser.add_argument("--description", default="", help="Краткое описание задачи (опционально)")
    args = parser.parse_args(argv)
    decision = route_task(args.prompt, subagent_type=args.subagent, description=args.description)
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
