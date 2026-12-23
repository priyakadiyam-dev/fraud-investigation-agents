"""Point-in-time features.

The same class builds training rows (by replaying history in order) and serves
live requests. Each transaction only sees what happened before it, so there is
no label leakage and no training/serving skew.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

FEATURES = [
    "amount", "amount_vs_mean", "amount_zscore", "amount_vs_max", "count_1h", "count_24h",
    "sum_24h", "small_count_1h", "same_merchant_1h", "minutes_since_last", "speed_kmh",
    "max_speed_24h",
    "new_device", "device_age_hours", "known_devices", "new_merchant", "new_country",
    "ip_mismatch", "is_ecom", "is_resale_category", "is_night", "history_count",
]
RESALE = {"electronics", "gift_cards", "travel"}
SMALL_AMOUNT = 5.0
WINDOW = timedelta(hours=24)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * math.asin(math.sqrt(a))


@dataclass
class CustomerState:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    max_amount: float = 0.0
    recent: deque = field(default_factory=deque)
    devices: dict[str, datetime] = field(default_factory=dict)
    merchants: set[str] = field(default_factory=set)
    countries: dict[str, int] = field(default_factory=dict)
    last_ts: datetime | None = None
    last_present: tuple[datetime, float, float, str] | None = None
    speeds: deque = field(default_factory=deque)  # (time, km per hour) over the last 24 hours

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 0.0


class FeatureStore:
    """In-memory customer state. Swap for Redis or DynamoDB to run several replicas."""

    def __init__(self) -> None:
        self.state: dict[str, CustomerState] = defaultdict(CustomerState)

    @staticmethod
    def _speed(s: CustomerState, tx: dict) -> float:
        """Speed needed to get here from the previous in-person payment."""
        if tx["channel"] == "ecom" or not s.last_present:
            return 0.0
        t0, lat, lon, _ = s.last_present
        km = haversine_km(lat, lon, tx["lat"], tx["lon"])
        hours = max(abs((tx["ts"] - t0).total_seconds()) / 3600, 1 / 60)
        return min(km / hours, 20000.0) if km > 50 else 0.0

    def compute(self, tx: dict) -> dict[str, float]:
        s = self.state[tx["customer_id"]]
        ts, amount = tx["ts"], float(tx["amount"])
        ecom = tx["channel"] == "ecom"
        day = [r for r in s.recent if timedelta(0) <= ts - r["ts"] <= WINDOW]
        hour = [r for r in day if ts - r["ts"] <= timedelta(hours=1)]

        speed = self._speed(s, tx)
        earlier = [v for t, v in s.speeds if timedelta(0) <= ts - t <= WINDOW]
        first_seen = s.devices.get(tx["device_id"]) if ecom else None
        return {
            "amount": amount,
            "amount_vs_mean": min(amount / s.mean, 100.0) if s.mean else 1.0,
            "amount_zscore": float(np.clip((amount - s.mean) / s.std, -10, 50)) if s.std else 0.0,
            "amount_vs_max": min(amount / s.max_amount, 100.0) if s.max_amount else 1.0,
            "count_1h": len(hour),
            "count_24h": len(day),
            "sum_24h": sum(r["amount"] for r in day),
            "small_count_1h": sum(r["amount"] < SMALL_AMOUNT for r in hour),
            "same_merchant_1h": sum(r["merchant_id"] == tx["merchant_id"] for r in hour),
            "minutes_since_last": (min(max((ts - s.last_ts).total_seconds() / 60, 0), 43200)
                                   if s.last_ts else 43200),
            "speed_kmh": speed,
            "max_speed_24h": 0.0 if ecom else max([speed, *earlier]),
            "new_device": int(ecom and first_seen is None and bool(s.devices)),
            "device_age_hours": ((ts - first_seen).total_seconds() / 3600
                                 if first_seen else (0.0 if ecom else -1.0)),
            "known_devices": len(s.devices),
            "new_merchant": int(tx["merchant_id"] not in s.merchants),
            "new_country": int(bool(s.countries) and tx["country"] not in s.countries),
            "ip_mismatch": int(ecom and tx["ip_country"] != tx["country"]),
            "is_ecom": int(ecom),
            "is_resale_category": int(tx["category"] in RESALE),
            "is_night": int(ts.hour < 6),
            "history_count": s.n,
        }

    def update(self, tx: dict) -> None:
        s = self.state[tx["customer_id"]]
        ts, amount = tx["ts"], float(tx["amount"])
        s.speeds.append((ts, self._speed(s, tx)))
        while ts - s.speeds[0][0] > WINDOW:
            s.speeds.popleft()
        s.n += 1
        delta = amount - s.mean
        s.mean += delta / s.n
        s.m2 += delta * (amount - s.mean)
        s.max_amount = max(s.max_amount, amount)
        s.recent.append({k: tx[k] for k in ("transaction_id", "ts", "amount", "merchant_id",
                                            "category", "city", "country", "channel")})
        while s.recent and ts - s.recent[0]["ts"] > WINDOW:
            s.recent.popleft()
        s.merchants.add(tx["merchant_id"])
        s.countries[tx["country"]] = s.countries.get(tx["country"], 0) + 1
        if tx["channel"] == "ecom":
            s.devices.setdefault(tx["device_id"], ts)
        else:
            s.last_present = (ts, tx["lat"], tx["lon"], tx["city"])
        s.last_ts = max(s.last_ts or ts, ts)

    def snapshot(self, customer_id: str) -> dict:
        """State an investigator may see, frozen before the new payment is added."""
        s = self.state[customer_id]
        return {"count": s.n, "mean_amount": round(s.mean, 2),
                "max_amount": round(s.max_amount, 2),
                "last_present_city": s.last_present[3] if s.last_present else ""}


def replay(df: pd.DataFrame, store: FeatureStore | None = None) -> pd.DataFrame:
    """Compute features for every row in time order."""
    store = store or FeatureStore()
    out = []
    for tx in df.to_dict("records"):
        out.append(store.compute(tx))
        store.update(tx)
    return pd.DataFrame(out, index=df.index)[FEATURES].astype(float)
