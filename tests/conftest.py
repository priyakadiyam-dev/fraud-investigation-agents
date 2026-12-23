from datetime import UTC, datetime, timedelta

import pytest

from fraudops.config import ROOT, Settings
from fraudops.data.generate import generate
from fraudops.features import replay
from fraudops.scoring import train
from fraudops.service import FraudService, Transaction

T0 = datetime(2026, 6, 1, 12, tzinfo=UTC)
KEYS = ("ingest-key:feed:ingest,analyst-key:Ana:analyst,senior-key:Sam:senior_analyst,"
        "auditor-key:Ada:auditor")


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    df = generate(500, seed=3)
    train(df, replay(df), out)
    return out


@pytest.fixture
def settings(artifacts, tmp_path):
    return Settings(_env_file=None, artifacts=artifacts, policies=ROOT / "knowledge/policies",
                    database=tmp_path / "cases.db", api_keys=KEYS, llm_provider="offline")


def tx(n: int, minutes: float = 0, **over) -> Transaction:
    base = dict(transaction_id=f"X-{n}", ts=T0 + timedelta(minutes=minutes), customer_id="C-1",
                merchant_id="M-1", merchant_name="Corner Shop", category="grocery", amount=40.0,
                city="Dallas", country="US", lat=32.78, lon=-96.8, channel="chip")
    return Transaction(**base | over)


def online(n: int, minutes: float = 0, **over) -> Transaction:
    return tx(n, minutes, **{"channel": "ecom", "device_id": "D-old", "ip_country": "US"} | over)


def warm(service: FraudService) -> None:
    """Give the customer 40 ordinary payments, half of them online."""
    for i in range(40):
        make = online if i % 2 else tx
        service.score(make(i, i * 1440 - 40 * 1440, amount=30 + i % 7))


def takeover(service: FraudService, n: int = 900, **over) -> dict:
    return service.score(online(n, 5, **{"device_id": "D-bad", "ip_country": "RO",
                                         "category": "electronics", "amount": 900.0,
                                         "merchant_id": "M-9"} | over))


@pytest.fixture
def service(settings):
    s = FraudService(settings)
    warm(s)
    return s
