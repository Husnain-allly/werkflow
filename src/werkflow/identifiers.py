"""Exact identifiers in support questions: error/message codes, fix IDs and versions.

For these, "similar" is dangerous: the technote for 4.1.1.2 or SQL0805N looks almost
identical to the one for 4.1.1.3 or SQL0805W. The exact-match check asks: does at least
one identifier from the question literally appear in a top retrieved document?
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Message/error codes and APAR fix IDs: letters then >= 3 digits, optional severity letter.
# SQL0805N, CWWKS1100A, AMQ9208E, BMXAA4214E, IT18432, PI12345, ANS1234E.
# >= 3 digits keeps product names like DB2, Win10, Java8, x64 out.
_CODE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{1,8}\d{3,}[A-Za-z]?)(?![A-Za-z0-9])")
# Bare numeric codes after an error keyword: "error 1152", "rc=2189", "error #2070".
_NUMERIC = re.compile(r"(?i)\b(?:error|err|code|rc|reason|return code)\s*[:#=]?\s*(\d{3,})\b")
# Versions: two or more dot-separated numbers, optional leading v. 4.1.1.2, 8.5, V7.0.0.3.
_VERSION = re.compile(r"(?<![\w.])[vV]?(\d+(?:\.\d+)+)(?![\w]|\.\d)")


@dataclass(frozen=True)
class Identifiers:
    codes: frozenset[str]
    versions: frozenset[str]

    @property
    def empty(self) -> bool:
        return not self.codes and not self.versions


def extract(text: str) -> Identifiers:
    codes = {m.upper() for m in _CODE.findall(text)}
    codes |= set(_NUMERIC.findall(text))
    versions = set(_VERSION.findall(text))
    return Identifiers(frozenset(codes), frozenset(versions))


def appears(identifier: str, text: str) -> bool:
    """Exact, case-insensitive match with boundaries: 4.1.1.1 does not match 4.1.1.10."""
    pattern = rf"(?<![A-Za-z0-9.]){re.escape(identifier)}(?![A-Za-z0-9]|\.\d)"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def check(ids: Identifiers, doc_texts: list[str], mode: str) -> bool:
    """True = evidence is consistent with the question's identifiers (or there are none).

    mode "codes":    require one of the question's codes, if it has any
    mode "versions": require one of the question's versions, if it has any
    mode "any":      require one identifier of any kind, if it has any
    mode "both":     codes rule AND versions rule
    """
    def found(group: frozenset[str]) -> bool:
        return any(appears(i, t) for i in group for t in doc_texts)

    if mode == "codes":
        return not ids.codes or found(ids.codes)
    if mode == "versions":
        return not ids.versions or found(ids.versions)
    if mode == "any":
        return ids.empty or found(ids.codes | ids.versions)
    if mode == "both":
        return (not ids.codes or found(ids.codes)) and (not ids.versions or found(ids.versions))
    raise ValueError(f"unknown mode: {mode}")
