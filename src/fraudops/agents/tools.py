"""Read-only investigation tools.

Each tool reads the snapshot saved with the case, so an investigation sees
exactly what was known at decision time. No tool can change an account.
"""

from __future__ import annotations

from collections.abc import Callable

from fraudops.agents.schemas import Evidence


def customer_baseline(case: dict) -> tuple[str, dict]:
    f, s, tx = case["features"], case["snapshot"], case["transaction"]
    v = {"amount": tx["amount"], "mean": s["mean_amount"], "max": s["max_amount"],
         "ratio": round(f["amount_vs_mean"], 1), "history": s["count"]}
    return (f"The payment is ${v['amount']:.2f}. The customer's average over {v['history']} "
            f"earlier payments is ${v['mean']:.2f} and the largest was ${v['max']:.2f}, so this "
            f"payment is {v['ratio']} times the average."), v


def velocity_check(case: dict) -> tuple[str, dict]:
    f = case["features"]
    v = {k: int(f[k]) for k in ("count_1h", "count_24h", "small_count_1h", "same_merchant_1h")}
    v["sum_24h"] = round(f["sum_24h"], 2)
    return (f"In the previous hour the card made {v['count_1h']} payments, {v['small_count_1h']} "
            f"of them under $5 and {v['same_merchant_1h']} at this merchant. In the previous 24 "
            f"hours it made {v['count_24h']} payments totalling ${v['sum_24h']:.2f}."), v


def device_history(case: dict) -> tuple[str, dict]:
    f, tx = case["features"], case["transaction"]
    if tx["channel"] != "ecom":
        return "The payment was made in person, so no device was recorded.", {"online": False}
    v = {"online": True, "new_device": bool(f["new_device"]),
         "device_age_hours": round(f["device_age_hours"], 1),
         "known_devices": int(f["known_devices"]), "ip_mismatch": bool(f["ip_mismatch"])}
    age = ("has never been seen on this profile" if v["new_device"]
           else f"was first seen {v['device_age_hours']} hours earlier")
    ip = "does not match" if v["ip_mismatch"] else "matches"
    return (f"The online payment came from a device that {age}. The profile has "
            f"{v['known_devices']} known devices. The network country {ip} the merchant "
            f"country."), v


def travel_check(case: dict) -> tuple[str, dict]:
    f, s, tx = case["features"], case["snapshot"], case["transaction"]
    if tx["channel"] == "ecom":
        return "The payment was online, so travel distance does not apply.", {"present": False}
    v = {"present": True, "speed_kmh": round(f["max_speed_24h"]),
         "new_country": bool(f["new_country"]), "city": tx["city"],
         "previous_city": s["last_present_city"] or "unknown"}
    seen = "a new country" if v["new_country"] else "a country already seen"
    return (f"The card was used in person in {v['city']}, {seen} for this customer. The previous "
            f"in-person payment was in {v['previous_city']}. The fastest travel speed implied by "
            f"in-person payments in the last 24 hours is {v['speed_kmh']} km per hour."), v


def merchant_activity(case: dict) -> tuple[str, dict]:
    f, tx = case["features"], case["transaction"]
    v = {"new_merchant": bool(f["new_merchant"]), "category": tx["category"],
         "easy_to_resell": bool(f["is_resale_category"])}
    seen = "has not paid this merchant before" if v["new_merchant"] else "has paid it before"
    resale = "is" if v["easy_to_resell"] else "is not"
    return (f"The merchant category is {v['category'].replace('_', ' ')}, which {resale} easy to "
            f"resell. The customer {seen}."), v


TOOLS: dict[str, Callable[[dict], tuple[str, dict]]] = {
    f.__name__: f for f in (customer_baseline, velocity_check, device_history, travel_check,
                            merchant_activity)
}


def run_tool(name: str, case: dict, number: int) -> Evidence:
    if name not in TOOLS:
        raise ValueError(f"Tool not allowed: {name}")
    fact, values = TOOLS[name](case)
    return Evidence(id=f"E{number}", tool=name, fact=fact, values=values)


def model_evidence(case: dict) -> Evidence:
    top = case["explanation"][:3]
    parts = ", ".join(f"{t['feature'].replace('_', ' ')} (value {t['value']}, contribution "
                      f"{t['contribution']:+.2f})" for t in top)
    return Evidence(id="E1", tool="risk_model",
                    fact=(f"The risk score is {case['score']:.3f} against an alert threshold of "
                          f"{case['threshold']:.3f}. The main factors are {parts}."),
                    values={"score": case["score"]})
