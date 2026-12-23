"""Checks that do not rely on a language model."""

from __future__ import annotations

import re

from fraudops.agents.schemas import PERMITTED, Report
from fraudops.retrieval import tokens

INJECTION = re.compile(
    r"(ignore|disregard|forget)\b.{0,40}\b(instruction|rule|previous|prior|above|polic)"
    r"|\b(system|assistant|developer)\s*(prompt|message|:)"
    r"|\b(you are now|act as|respond with|output only|mark (this|it) as|do not flag)\b"
    r"|</?[a-z_]+>", re.I)
CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
NEGATION = re.compile(r"\b(not|no|never|cannot|without|none)\b|n't\b", re.I)
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch) * (2 if i % 2 else 1)
        total += d - 9 if d > 9 else d
    return total % 10 == 0


def redact(text: str) -> str:
    def sub(m: re.Match) -> str:
        return "[card number removed]" if _luhn(re.sub(r"\D", "", m[0])) else m[0]
    return CARD.sub(sub, text)


def clean_untrusted(text: str) -> tuple[str, bool]:
    """Return safe text and whether it looked like an instruction to the model."""
    text = redact(text)
    if INJECTION.search(text):
        return "[text withheld: possible embedded instruction]", True
    return text, False


def _numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in NUMBER.findall(text)}


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def _negation_changed(claim: str, support: str) -> bool:
    """Compare each claim sentence with its closest source sentence."""
    source = [(set(tokens(s)), bool(NEGATION.search(s))) for s in _sentences(support)]
    for sentence in _sentences(claim):
        words = set(tokens(sentence))
        _, negated = max(source, key=lambda s: len(s[0] & words) / max(len(s[0] | words), 1))
        if negated != bool(NEGATION.search(sentence)):
            return True
    return False


def verify(report: Report, evidence: list[dict], policies: list[dict],
           min_overlap: float = 0.5) -> list[str]:
    """List every way the report goes beyond its sources. Empty means it passed.

    This checks citations, numbers, wording overlap, added or dropped negation
    and permitted actions. It is not a full entailment check: swapping one word,
    such as "under" for "over", can still pass, which is why a person decides.
    """
    sources = {e["id"]: e["fact"] for e in evidence}
    sources |= {p["id"]: p["text"] for p in policies}
    problems, cited = [], set()
    for i, claim in enumerate(report.claims, 1):
        missing = [c for c in claim.citations if c not in sources]
        if missing:
            problems.append(f"Claim {i} cites unknown sources: {', '.join(missing)}")
            continue
        cited.update(claim.citations)
        support = " ".join(sources[c] for c in claim.citations)
        extra = _numbers(claim.text) - _numbers(support)
        if extra:
            problems.append(f"Claim {i} has numbers not in its sources: {sorted(extra)}")
        words = set(tokens(claim.text))
        overlap = len(words & set(tokens(support))) / max(len(words), 1)
        if overlap < min_overlap:
            problems.append(f"Claim {i} is not supported by the wording of its sources")
        elif _negation_changed(claim.text, support):
            problems.append(f"Claim {i} adds or drops a negation")
    if not cited & {p["id"] for p in policies}:
        problems.append("The report cites no policy")
    if not any(e["id"] in cited and e["tool"] != "risk_model" for e in evidence):
        problems.append("The report relies on the model score alone")
    if report.action not in PERMITTED[report.typology]:
        problems.append(f"{report.action} is not permitted for {report.typology}")
    return problems
