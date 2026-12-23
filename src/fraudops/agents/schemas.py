from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

Typology = Literal["account_takeover", "card_testing", "cloned_card", "likely_genuine",
                   "unexplained"]
Action = Literal["APPROVE", "STEP_UP", "HOLD", "BLOCK_CARD", "ESCALATE"]
ToolName = Literal["customer_baseline", "velocity_check", "device_history", "travel_check",
                   "merchant_activity"]

# Actions policy permits for each finding. Enforced in code, not in the prompt.
PERMITTED: dict[str, set[str]] = {
    "account_takeover": {"BLOCK_CARD", "HOLD"},
    "card_testing": {"BLOCK_CARD", "HOLD"},
    "cloned_card": {"HOLD", "BLOCK_CARD"},
    "likely_genuine": {"STEP_UP", "APPROVE"},
    "unexplained": {"ESCALATE", "HOLD", "STEP_UP"},
}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Plan(Strict):
    hypothesis: Typology
    tools: list[ToolName] = Field(min_length=1, max_length=5)


class Assessment(Strict):
    typology: Typology
    more_tools: list[ToolName] = Field(default_factory=list, max_length=5)


class Claim(Strict):
    text: str = Field(min_length=5, max_length=400)
    citations: list[str] = Field(min_length=1, max_length=5)


class Report(Strict):
    typology: Typology
    action: Action
    claims: list[Claim] = Field(min_length=2, max_length=12)
    uncertainty: str = Field(max_length=400)


class Evidence(BaseModel):
    id: str
    tool: str
    fact: str
    values: dict[str, float | int | str | bool]


class State(TypedDict, total=False):
    case: dict
    hypothesis: str
    typology: str
    pending_tools: list[str]
    evidence: list[dict]
    rounds: int
    policies: list[dict]
    report: dict
    problems: list[str]
    attempts: int
    fallback: bool
    flags: list[str]
    decision: dict
    trace: list[dict]
