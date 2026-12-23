"""The LangGraph investigation workflow.

plan -> gather <-> assess -> policy -> write <-> verify -> human review -> close
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from functools import wraps

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from fraudops.agents.guardrails import clean_untrusted, verify
from fraudops.agents.reasoners import Reasoner, RuleReasoner
from fraudops.agents.schemas import Report, State
from fraudops.agents.tools import model_evidence, run_tool
from fraudops.retrieval import PolicyIndex

log = logging.getLogger("fraudops.agents")
MAX_ROUNDS = 2
MAX_DRAFTS = 2

POLICY_QUERY = {
    "account_takeover": "block card unrecognised device high-value online purchases takeover",
    "card_testing": "card testing run of small online payments block card",
    "cloned_card": "impossible travel suspected clone hold payment contact customer",
    "likely_genuine": "step-up authentication genuine customer moderate risk",
    "unexplained": "escalate no known pattern fits high risk score",
}


def build_graph(index: PolicyIndex, reasoner: Reasoner, checkpointer=None,
                on_step: Callable[[str, float], None] | None = None):
    rules = RuleReasoner()

    def traced(fn):
        @wraps(fn)
        def inner(state: State) -> dict:
            start = time.perf_counter()
            update = fn(state)
            ms = round((time.perf_counter() - start) * 1000, 2)
            detail = update.pop("_detail", "")
            log.info("case=%s step=%s ms=%s %s", state["case"]["case_id"], fn.__name__, ms, detail)
            if on_step:
                on_step(fn.__name__, ms / 1000)
            step = {"step": fn.__name__, "ms": ms, "detail": detail}
            return update | {"trace": [*state.get("trace", []), step]}
        return inner

    def decide(state: State, method: str, *args):
        """Ask the reasoner, or fall back to rules if it fails for any reason."""
        if not state.get("fallback"):
            try:
                return getattr(reasoner, method)(*args), {}
            except Exception as e:  # provider, network and parsing errors all fall back
                log.warning("case=%s reasoner failed: %s", state["case"]["case_id"],
                            type(e).__name__)
        return getattr(rules, method)(*args), {"fallback": True}

    @traced
    def plan(state: State) -> dict:
        case = {**state["case"], "transaction": dict(state["case"]["transaction"])}
        name, suspicious = clean_untrusted(case["transaction"]["merchant_name"])
        case["transaction"]["merchant_name"] = name
        p, extra = decide(state, "plan", case)
        return {"case": case, "hypothesis": p.hypothesis, "pending_tools": p.tools,
                "evidence": [model_evidence(case).model_dump()], "rounds": 0, "attempts": 0,
                "flags": ["possible_prompt_injection"] if suspicious else [],
                "_detail": f"hypothesis={p.hypothesis} tools={p.tools}"} | extra

    @traced
    def gather(state: State) -> dict:
        evidence = list(state["evidence"])
        for name in dict.fromkeys(state["pending_tools"]):
            if name not in {e["tool"] for e in evidence}:
                evidence.append(run_tool(name, state["case"], len(evidence) + 1).model_dump())
        return {"evidence": evidence, "pending_tools": [], "rounds": state["rounds"] + 1,
                "_detail": f"evidence={len(evidence)}"}

    @traced
    def assess(state: State) -> dict:
        a, extra = decide(state, "assess", state["case"], state["evidence"])
        have = {e["tool"] for e in state["evidence"]}
        more = [t for t in a.more_tools if t not in have]
        return {"typology": a.typology, "pending_tools": more,
                "_detail": f"typology={a.typology} more={more}"} | extra

    @traced
    def policy(state: State) -> dict:
        # Analysts read every report, so search always runs at analyst clearance.
        hits = index.search(POLICY_QUERY[state["typology"]], role="analyst", k=4)
        return {"policies": [{"id": h.id, "title": h.title, "section": h.section, "text": h.text}
                             for h in hits], "_detail": str([h.id for h in hits])}

    @traced
    def write(state: State) -> dict:
        r, extra = decide(state, "write", state["case"], state["typology"], state["evidence"],
                          state["policies"], state.get("problems", []))
        return {"report": r.model_dump(), "attempts": state["attempts"] + 1,
                "_detail": f"action={r.action}"} | extra

    @traced
    def check(state: State) -> dict:
        problems = verify(Report(**state["report"]), state["evidence"], state["policies"])
        update: dict = {"problems": problems, "_detail": f"problems={len(problems)}"}
        if problems and state["attempts"] >= MAX_DRAFTS:
            update["fallback"] = True
        return update

    def human_review(state: State) -> dict:
        decision = interrupt({"case_id": state["case"]["case_id"], "report": state["report"]})
        return {"decision": decision}

    g = StateGraph(State)
    for node in (plan, gather, assess, policy, write, check, human_review):
        g.add_node(node.__name__, node)
    g.add_edge(START, "plan")
    g.add_edge("plan", "gather")
    g.add_edge("gather", "assess")
    g.add_conditional_edges(
        "assess", lambda s: "gather" if s["pending_tools"] and s["rounds"] < MAX_ROUNDS
        else "policy", ["gather", "policy"])
    g.add_edge("policy", "write")
    g.add_edge("write", "check")
    # The rule-based draft quotes its sources, so the last attempt always ends the loop.
    g.add_conditional_edges(
        "check", lambda s: "write" if s["problems"] and s["attempts"] <= MAX_DRAFTS
        else "human_review", ["write", "human_review"])
    g.add_edge("human_review", END)
    return g.compile(checkpointer=checkpointer)
