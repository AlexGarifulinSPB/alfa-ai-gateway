# Alfa AI Gateway вЂ” Unified Multi-Provider AI Model Router & Policy Gateway

[![Website](https://img.shields.io/badge/Website-gruppa--alfa.tech-D4AA5A?style=flat-square)](https://gruppa-alfa.tech/)
[![Stack](https://img.shields.io/badge/Stack-Python%20FastAPI%20%7C%20OpenAI--Compatible%20API-28B47E?style=flat-square)](https://gruppa-alfa.tech/)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**Alfa AI Gateway** is a unified, policy-driven AI model router and OpenAI-compatible gateway that balances autonomous agent and application workloads across cloud LLM providers (xAI Grok, Claude, Gemini, OpenAI) and local GPU/CPU inference nodes with quota-aware failover and approval-based model discovery.

## Highlights

- **Multi-Pool Quota Balancing:** Routes requests by task profile (`auto:triage`, `auto:code`, `auto:architect`, `auto:security`) across local unlimited pools and cloud frontier models.
- **OpenAI-Compatible Surface:** Drop-in `/v1/chat/completions` proxy with structured telemetry, dedup caching, and automatic fallback on 429/5xx.
- **Zero-Trust Ready:** Integrates cleanly with [Alfa Vault](https://github.com/AlexGarifulinSPB/alfa-vault) so downstream coding agents never hold raw provider API keys.
- **Approval-Based Discovery:** Safe policy guards and tests before promoting newly discovered upstream models into production routing.

## Quick Start

```bash
pip install -e ".[dev]"
cp .env.example .env
pytest -v
```

Ecosystem storefront: https://gruppa-alfa.tech/
