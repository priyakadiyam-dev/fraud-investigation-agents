"""Synthetic card transactions with labelled fraud patterns.

No real customer data is used. The generator deliberately includes legitimate
behaviour that looks suspicious (holidays abroad, new phones, large one-off
purchases) and low-signal fraud that looks normal, so the model cannot reach a
perfect score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

START = pd.Timestamp("2026-01-01", tz="UTC")
DAYS = 120

# city -> (country, lat, lon)
CITIES = {
    "Dallas": ("US", 32.78, -96.80),
    "New York": ("US", 40.71, -74.01),
    "Chicago": ("US", 41.88, -87.63),
    "Seattle": ("US", 47.61, -122.33),
    "Miami": ("US", 25.76, -80.19),
    "Denver": ("US", 39.74, -104.99),
    "London": ("GB", 51.51, -0.13),
    "Lagos": ("NG", 6.52, 3.38),
    "Bucharest": ("RO", 44.43, 26.10),
    "Mexico City": ("MX", 19.43, -99.13),
    "Singapore": ("SG", 1.35, 103.82),
}
HOME_CITIES = ["Dallas", "New York", "Chicago", "Seattle", "Miami", "Denver"]
FOREIGN_CITIES = ["London", "Lagos", "Bucharest", "Mexico City", "Singapore"]

# category -> (median amount, sigma, share of spend events, share online)
CATEGORIES = {
    "grocery": (52, 0.5, 0.28, 0.10),
    "restaurant": (34, 0.6, 0.24, 0.12),
    "fuel": (43, 0.3, 0.12, 0.00),
    "retail": (68, 0.8, 0.16, 0.45),
    "subscription": (15, 0.4, 0.10, 1.00),
    "electronics": (210, 0.9, 0.04, 0.60),
    "travel": (320, 0.8, 0.04, 0.80),
    "gift_cards": (60, 0.6, 0.02, 0.70),
}

COLUMNS = [
    "transaction_id", "ts", "customer_id", "merchant_id", "merchant_name", "category",
    "amount", "city", "country", "lat", "lon", "channel", "device_id", "ip_country",
    "is_fraud", "typology",
]


@dataclass
class Customer:
    customer_id: str
    home: str
    spend_scale: float
    daily_rate: float
    devices: list[str]


class Generator:
    def __init__(self, n_customers: int = 1500, seed: int = 7):
        self.rng = np.random.default_rng(seed)
        self.rows: list[dict] = []
        self.device_seq = 0
        self.merchants = {
            c: [(f"M-{c[:3].upper()}{i:03d}", f"{c.replace('_', ' ').title()} Merchant {i:03d}")
                for i in range(40)]
            for c in CATEGORIES
        }
        self.customers = [self._customer(i) for i in range(n_customers)]

    def _device(self) -> str:
        self.device_seq += 1
        return f"D-{self.device_seq:06d}"

    def _customer(self, i: int) -> Customer:
        return Customer(
            customer_id=f"C-{i:05d}",
            home=str(self.rng.choice(HOME_CITIES)),
            spend_scale=float(self.rng.lognormal(0, 0.35)),
            daily_rate=float(np.clip(self.rng.gamma(3, 0.13), 0.1, 1.5)),
            devices=[self._device()],
        )

    def _emit(self, c: Customer, ts, category, *, amount=None, city=None, channel=None,
              device=None, ip_country=None, merchant=None, typology="none"):
        median, sigma, _, online = CATEGORIES[category]
        if amount is None:
            amount = median * c.spend_scale * self.rng.lognormal(0, sigma)
        if channel is None:
            channel = "ecom" if self.rng.random() < online else str(
                self.rng.choice(["chip", "contactless"]))
        city = city or c.home
        country, lat, lon = CITIES[city]
        if merchant is None:
            pool = self.merchants[category]
            merchant = pool[int(self.rng.integers(len(pool)))]
        ecom = channel == "ecom"
        self.rows.append({
            "ts": ts, "customer_id": c.customer_id, "merchant_id": merchant[0],
            "merchant_name": merchant[1], "category": category,
            "amount": round(max(float(amount), 0.5), 2), "city": city, "country": country,
            "lat": lat, "lon": lon, "channel": channel,
            "device_id": (device or c.devices[-1]) if ecom else "",
            "ip_country": (ip_country or country) if ecom else "",
            "is_fraud": int(typology != "none"), "typology": typology,
        })

    def _time(self, day: float):
        hour = float(np.clip(self.rng.normal(14.5, 4.5), 0, 23.99))
        return START + pd.Timedelta(days=int(day), hours=hour)

    def _legit(self, c: Customer):
        names = list(CATEGORIES)
        weights = np.array([CATEGORIES[n][2] for n in names])
        trip_start = self.rng.uniform(5, DAYS - 10) if self.rng.random() < 0.22 else None
        trip_city = str(self.rng.choice(FOREIGN_CITIES))
        phone_day = self.rng.uniform(5, DAYS) if self.rng.random() < 0.35 else None
        for day in range(DAYS):
            if phone_day is not None and day == int(phone_day):
                c.devices.append(self._device())
            for _ in range(self.rng.poisson(c.daily_rate)):
                away = trip_start is not None and trip_start + 1 < day < trip_start + 8
                category = str(self.rng.choice(names, p=weights / weights.sum()))
                amount = None
                if self.rng.random() < 0.012:  # genuine large purchase
                    category = str(self.rng.choice(["electronics", "travel"]))
                    amount = self.rng.uniform(700, 2600)
                self._emit(c, self._time(day), category, amount=amount,
                           city=trip_city if away else None)
            if self.rng.random() < 0.004:  # legitimate burst of small online buys
                t = self._time(day)
                m = self.merchants["subscription"][int(self.rng.integers(40))]
                for k in range(int(self.rng.integers(3, 6))):
                    self._emit(c, t + pd.Timedelta(minutes=4 * k), "subscription",
                               amount=self.rng.uniform(1, 12), channel="ecom", merchant=m)

    def _account_takeover(self, c: Customer, t):
        device = self._device()
        ip = str(self.rng.choice(["US", "NG", "RO"], p=[0.4, 0.3, 0.3]))
        for _ in range(int(self.rng.integers(2, 6))):
            self._emit(c, t, str(self.rng.choice(["electronics", "gift_cards", "travel"])),
                       amount=self.rng.lognormal(5.9, 0.6), channel="ecom", device=device,
                       ip_country=ip, typology="account_takeover")
            t += pd.Timedelta(minutes=float(self.rng.uniform(4, 90)))

    def _card_testing(self, c: Customer, t):
        device = self._device()
        m = self.merchants["subscription"][int(self.rng.integers(40))]
        for _ in range(int(self.rng.integers(4, 10))):
            self._emit(c, t, "subscription", amount=self.rng.uniform(0.5, 4), channel="ecom",
                       device=device, merchant=m, typology="card_testing")
            t += pd.Timedelta(minutes=float(self.rng.uniform(0.3, 5)))
        self._emit(c, t + pd.Timedelta(minutes=20), "electronics",
                   amount=self.rng.uniform(300, 1400), channel="ecom", device=device,
                   typology="card_testing")

    def _cloned_card(self, c: Customer, t):
        self._emit(c, t, "grocery", channel="chip")  # genuine purchase at home
        city = str(self.rng.choice(FOREIGN_CITIES))
        t += pd.Timedelta(hours=float(self.rng.uniform(0.6, 4)))
        for _ in range(int(self.rng.integers(1, 4))):
            self._emit(c, t, str(self.rng.choice(["retail", "electronics", "fuel"])),
                       amount=self.rng.lognormal(5.0, 0.7), channel="chip", city=city,
                       typology="cloned_card")
            t += pd.Timedelta(minutes=float(self.rng.uniform(10, 60)))

    def _low_signal(self, c: Customer, t):
        """Looks almost ordinary. Expected to be missed often."""
        self._emit(c, t, str(self.rng.choice(["retail", "gift_cards", "electronics"])),
                   amount=self.rng.lognormal(4.8, 0.6), channel="ecom", typology="low_signal")

    def run(self) -> pd.DataFrame:
        for c in self.customers:
            self._legit(c)
        patterns = [self._account_takeover, self._card_testing, self._cloned_card,
                    self._low_signal]
        for c in self.customers:
            if self.rng.random() < 0.16:
                k = int(self.rng.choice(4, p=[0.34, 0.16, 0.26, 0.24]))
                patterns[k](c, self._time(self.rng.uniform(10, DAYS - 1)))
        df = pd.DataFrame(self.rows).sort_values("ts", kind="stable").reset_index(drop=True)
        df.insert(0, "transaction_id", [f"T-{i:07d}" for i in range(len(df))])
        return df[COLUMNS]


def generate(n_customers: int = 1500, seed: int = 7) -> pd.DataFrame:
    return Generator(n_customers, seed).run()
