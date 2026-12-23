"""HTTP API and the analyst console."""

from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from fraudops.agents.schemas import Action
from fraudops.config import Settings
from fraudops.service import Conflict, FraudService, NotAllowed, Transaction

ROLES = {"ingest", "analyst", "senior_analyst", "auditor"}
REVIEWERS = ("analyst", "senior_analyst")


class User(BaseModel):
    name: str
    role: str


class DecisionIn(BaseModel):
    action: Action
    reason: str = Field(default="", max_length=1000)


def parse_keys(raw: str) -> dict[str, User]:
    keys = {}
    for entry in filter(None, (e.strip() for e in raw.split(","))):
        key, name, role = entry.split(":")
        if role not in ROLES or len(key) < 8:
            raise ValueError("Each API key needs a known role and at least 8 characters")
        keys[key] = User(name=name, role=role)
    return keys


def needs(*roles: str):
    def check(request: Request, x_api_key: Annotated[str, Header()] = "") -> User:
        for key, user in request.app.state.keys.items():
            if hmac.compare_digest(key.encode(), x_api_key.encode()):
                if user.role not in roles:
                    raise HTTPException(403, "Your role cannot do this")
                return user
        raise HTTPException(401, "Missing or unknown API key")
    return Depends(check)


def _service(request: Request) -> FraudService:
    return request.app.state.service


Service = Annotated[FraudService, Depends(_service)]


def create_app(settings: Settings | None = None, service: FraudService | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO)
        app.state.keys = parse_keys(settings.api_keys)
        if service:
            app.state.service = service
        else:
            history = settings.artifacts / "transactions.pkl"
            seeded = FraudService.seed(pd.read_pickle(history)) if history.exists() else None
            app.state.service = FraudService(settings, seeded)
            # Finish investigations that a restart interrupted.
            for case in app.state.service.store.cases("investigating"):
                app.state.service.investigate(case["case_id"])
        yield

    app = FastAPI(title="Fraud Investigation Agents", version="0.1.0", lifespan=lifespan)

    @app.post("/v1/transactions")
    def post_transaction(tx: Transaction, jobs: BackgroundTasks, s: Service,
                         _: Annotated[User, needs("ingest")]) -> dict:
        try:
            result = s.score(tx)
        except Conflict as e:
            raise HTTPException(409, str(e)) from e
        if result["case_id"] and not result["duplicate"]:
            jobs.add_task(s.investigate, result["case_id"])
        return result

    @app.get("/v1/me")
    def me(user: Annotated[User, needs(*REVIEWERS, "auditor")]) -> User:
        return user

    @app.get("/v1/cases")
    def list_cases(s: Service, _: Annotated[User, needs(*REVIEWERS, "auditor")],
                   status: Literal["investigating", "awaiting_review", "failed", "closed"]
                   | None = None) -> list[dict]:
        return [{"case_id": c["case_id"], "status": c["status"], "score": round(c["score"], 3),
                 "amount": c["body"]["transaction"]["amount"],
                 "typology": c["result"]["typology"] if c["result"] else None,
                 "action": c["result"]["report"]["action"] if c["result"] else None}
                for c in s.store.cases(status)]

    @app.get("/v1/cases/{case_id}")
    def get_case(case_id: str, s: Service,
                 _: Annotated[User, needs(*REVIEWERS, "auditor")]) -> dict:
        case = s.store.case(case_id)
        if not case:
            raise HTTPException(404, "Case not found")
        return case

    @app.post("/v1/cases/{case_id}/decision")
    def decide(case_id: str, d: DecisionIn, s: Service,
               user: Annotated[User, needs(*REVIEWERS)]) -> dict:
        try:
            return s.decide(case_id, user.name, user.role, d.action, d.reason)
        except KeyError as e:
            raise HTTPException(404, "Case not found") from e
        except NotAllowed as e:
            raise HTTPException(403, str(e)) from e
        except Conflict as e:
            raise HTTPException(409, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/v1/audit")
    def audit(s: Service, _: Annotated[User, needs("auditor")],
              case_id: str | None = None) -> dict:
        return {"intact": s.store.audit_intact(), "entries": s.store.audit(case_id)}

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", response_class=HTMLResponse)
    def console() -> str:
        return (Path(__file__).parent / "static" / "console.html").read_text(encoding="utf-8")

    return app
