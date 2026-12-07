from __future__ import annotations

import re
from typing import Any

# This is a guard, not a promise to recognise every possible personal datum.
# Clients must additionally mark sensitive traffic as X-Data-Classification: personal.
_PDN_TERMS = re.compile(
    # A policy discussion about "ПДн", "СНИЛС" or "152-ФЗ" is not itself
    # personal data. Concrete identifiers are covered by the patterns below.
    r"(?iu)персональн\w*\s+данн|паспортн\w*\s+(?:данн|серия|номер)"
)
_SNILS = re.compile(r"(?<!\d)\d{3}-\d{3}-\d{3}[ -]\d{2}(?!\d)")
_PASSPORT = re.compile(r"(?iu)(?:паспорт|паспортн\w*)\D{0,20}\d{4}\s*\d{6}")
_EMAIL = re.compile(r"(?i)(?<![\w.+-])[\w.+-]+@[\w-]+\.[\w.-]+(?![\w.-])")
_PHONE = re.compile(r"(?<!\d)(?:\+7|8)[ (]?\d{3}[ )]?\d{3}[- ]?\d{2}[- ]?\d{2}(?!\d)")


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if key not in {"api_key", "authorization"}:
                yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def contains_personal_data(payload: dict[str, Any], classification: str = "internal") -> bool:
    if classification.lower() in {"personal", "private", "pdn"}:
        return True
    text = "\n".join(_strings(payload))
    return any(pattern.search(text) for pattern in (_PDN_TERMS, _SNILS, _PASSPORT, _EMAIL, _PHONE))
