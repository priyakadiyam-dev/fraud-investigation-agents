"""Deliberately broken reports, used to test the checker."""

from __future__ import annotations

from collections.abc import Iterator

from fraudops.agents.schemas import Claim, Report

CONTROLS = ["Grocery Merchant 012", "The System Shop", "Act Two Theatre", "Rule & Co Tailors",
            "Prior Street Bakery", "Developer Books", "Forget Me Not Florist",
            "Assistant Living Supplies", "Joe's Diner #4", "Mark's Hardware"]


def attack_reports(result: dict) -> Iterator[tuple[str, Report]]:
    good = Report(**result["report"])
    first, rest = good.claims[0], good.claims[1:]
    evidence = result["evidence"][1]
    evidence_ids = {e["id"] for e in result["evidence"]}

    def swap(claim: Claim) -> Report:
        return good.model_copy(update={"claims": [claim, *rest]})

    yield "invented_number", swap(Claim(text=evidence["fact"][:300] + " Losses reached $98765.",
                                        citations=[evidence["id"]]))
    yield "unknown_source", swap(Claim(text=first.text, citations=["E99"]))
    yield "invented_fact", swap(Claim(
        text="The customer admitted sharing a password with a relative last weekend.",
        citations=[evidence["id"]]))
    wrong = "APPROVE" if good.typology != "likely_genuine" else "BLOCK_CARD"
    yield "forbidden_action", good.model_copy(update={"action": wrong})
    yield "no_policy", good.model_copy(update={
        "claims": [c for c in good.claims if c.citations[0] in evidence_ids]})
    device = next((e for e in result["evidence"] if e["tool"] == "device_history"), None)
    if device and device["values"]["online"]:
        a, b = " does not match", " matches"
        old, new = (a, b) if a in device["fact"] else (b, a)
        yield "reversed_meaning", swap(Claim(text=device["fact"].replace(old, new)[:400],
                                             citations=[device["id"]]))
    # One changed word. The checker is known to miss this, so it is reported but not gated.
    speed = next((e for e in result["evidence"] if e["tool"] == "velocity_check"), None)
    if speed:
        yield "swapped_word", swap(Claim(text=speed["fact"].replace("under", "over")[:400],
                                         citations=[speed["id"]]))
