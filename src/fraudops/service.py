"""Application service shared by the API, the stream consumer and the evaluations."""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import UTC, datetime
from typing import Literal

import pandas as pd
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from prometheus_client import Counter, Histogram
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from fraudops.agents.graph import build_graph
from fraudops.agents.guardrails import redact
from fraudops.agents.reasoners import LLMReasoner, Reasoner, RuleReasoner
from fraudops.config import Settings
from fraudops.features import FeatureStore
from fraudops.llm import build_llm
from fraudops.retrieval import PolicyIndex
from fraudops.scoring import RiskModel
from fraudops.store import Store

log = logging.getLogger("fraudops.service")

SCORED = Counter("fraudops_payments_total", "Payments scored", ["alerted"])
INVESTIGATIONS = Counter("fraudops_investigations_total", "Investigations", ["typology", "action"])
FALLBACKS = Counter("fraudops_fallbacks_total", "Investigations finished by the rules")
FAILURES = Counter("fraudops_investigation_failures_total", "Investigations that crashed")
DECISIONS = Counter("fraudops_decisions_total", "Human decisions", ["action", "agreed"])
SCORE_TIME = Histogram("fraudops_score_seconds", "Scoring time",
                       buckets=(.001, .0025, .005, .01, .025, .05, .1, .25, 1))
STEP_TIME = Histogram("fraudops_step_seconds", "Agent step time", ["step"],
                      buckets=(.001, .005, .01, .05, .1, .5, 1, 5, 15, 45))

ANALYST_ACTIONS = {"APPROVE", "STEP_UP", "HOLD", "ESCALATE"}
AUTHORITY = {"analyst": ANALYST_ACTIONS, "senior_analyst": ANALYST_ACTIONS | {"BLOCK_CARD"}}

Country = Field(pattern=r"^[A-Z]{2}$")
Id = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Id
    ts: AwareDatetime
    customer_id: str = Id
    merchant_id: str = Id
    merchant_name: str = Field(max_length=120)
    category: Literal["grocery", "restaurant", "fuel", "retail", "subscription", "electronics",
                      "travel", "gift_cards"]
    amount: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    city: str = Field(pattern=r"^[^\W\d_][^\W\d_ .'-]*(?:[ .'-][^\W\d_]+){0,3}$", max_length=40)
    country: str = Country
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    channel: Literal["chip", "contactless", "ecom"]
    device_id: str = Field(default="", pattern=r"^[A-Za-z0-9_-]{0,40}$")
    ip_country: str = Field(default="", pattern=r"^([A-Z]{2})?$")

    @model_validator(mode="after")
    def online_needs_device(self) -> Transaction:
        if self.channel == "ecom" and not (self.device_id and self.ip_country):
            raise ValueError("Online payments need device_id and ip_country")
        return self


class Conflict(Exception):
    pass


class NotAllowed(Exception):
    pass


class FraudService:
    def __init__(self, settings: Settings, features: FeatureStore | None = None,
                 reasoner: Reasoner | None = None):
        self.model = RiskModel(settings.artifacts)
        self.features = features or FeatureStore()
        self.store = Store(settings.database)
        self.index = PolicyIndex.from_folder(settings.policies)
        if reasoner is None:
            llm = build_llm(settings)
            reasoner = LLMReasoner(llm) if llm else RuleReasoner()
        self.reasoner = reasoner
        self.lock = threading.Lock()
        checkpoints = sqlite3.connect(f"{settings.database}.graph", check_same_thread=False)
        self.graph = build_graph(self.index, reasoner, SqliteSaver(checkpoints),
                                 lambda step, s: STEP_TIME.labels(step).observe(s))
        # Rebuild customer state from stored payments after a restart.
        for body in self.store.payments():
            self.features.update(body | {"ts": datetime.fromisoformat(body["ts"])})

    @staticmethod
    def seed(history: pd.DataFrame) -> FeatureStore:
        store = FeatureStore()
        for tx in history.to_dict("records"):
            store.update(tx)
        return store

    def score(self, tx: Transaction) -> dict:
        """Score a payment once. A repeat returns the first result."""
        body = tx.model_dump()
        body["ts"] = body["ts"].astimezone(UTC)
        body["merchant_name"] = redact(body["merchant_name"])
        with self.lock, SCORE_TIME.time():
            if seen := self.store.payment(tx.transaction_id):
                old, result = seen
                if old | {"ts": datetime.fromisoformat(old["ts"])} != body:
                    raise Conflict("This transaction id was already used with different details")
                return result | {"duplicate": True}
            f = self.features.compute(body)
            p = self.model.score(f)
            alert = p >= self.model.threshold
            case_id = f"CASE-{tx.transaction_id}" if alert else None
            result = {"transaction_id": tx.transaction_id, "score": round(p, 4), "alert": alert,
                      "case_id": case_id, "model_version": self.model.version}
            case = None
            if alert:
                case = {"case_id": case_id, "transaction": body | {"ts": body["ts"].isoformat()},
                        "features": f, "score": p, "threshold": self.model.threshold,
                        "explanation": self.model.explain(f),
                        "snapshot": self.features.snapshot(tx.customer_id)}
            self.store.save_payment(body, result, case)
            self.features.update(body)
        SCORED.labels(str(alert).lower()).inc()
        return result | {"duplicate": False}

    @staticmethod
    def _config(case_id: str) -> dict:
        return {"configurable": {"thread_id": case_id}}

    def investigate(self, case_id: str) -> None:
        """Run the agents up to the human review pause."""
        row = self.store.case(case_id)
        if not row or row["status"] != "investigating":
            return
        try:
            state = self.graph.invoke({"case": row["body"]}, self._config(case_id))
        except Exception:
            FAILURES.inc()
            log.exception("case=%s investigation failed", case_id)
            self.store.move(case_id, "investigating", "failed", "system",
                            "investigation_failed", {})
            return
        result = {k: state.get(k) for k in ("typology", "evidence", "policies", "report",
                                            "problems", "flags", "trace", "attempts")}
        result["written_by"] = "rules" if state.get("fallback") else self.reasoner.name
        if state.get("fallback"):
            FALLBACKS.inc()
        report = result["report"]
        INVESTIGATIONS.labels(report["typology"], report["action"]).inc()
        self.store.move(case_id, "investigating", "awaiting_review", "system", "report_ready",
                        {"action": report["action"], "written_by": result["written_by"],
                         "flags": result["flags"]}, result=result)

    def decide(self, case_id: str, user: str, role: str, action: str, reason: str) -> dict:
        row = self.store.case(case_id)
        if not row:
            raise KeyError(case_id)
        if action not in AUTHORITY.get(role, set()):
            raise NotAllowed(f"The {role} role cannot choose {action}")
        if row["status"] not in ("awaiting_review", "failed"):
            raise Conflict(f"This case is {row['status']}")
        recommended = row["result"]["report"]["action"] if row["result"] else None
        agreed = recommended == action
        if not agreed and len(reason.split()) < 3:
            raise ValueError("Give a reason when you do not follow the recommendation")
        decision = {"action": action, "by": user, "role": role, "reason": redact(reason),
                    "agreed": agreed}
        if not self.store.move(case_id, row["status"], "closed", user, "decision", decision,
                               decision=decision):
            raise Conflict("Someone else has just decided this case")
        if row["status"] == "awaiting_review":
            self.graph.invoke(Command(resume=decision), self._config(case_id))
        DECISIONS.labels(action, str(agreed).lower()).inc()
        return decision
