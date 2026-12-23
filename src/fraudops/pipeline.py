"""Command line entry point: `python -m fraudops.pipeline build`."""

from __future__ import annotations

import argparse
import json

from fraudops.config import settings
from fraudops.data.generate import generate
from fraudops.features import replay
from fraudops.scoring import train


def build(customers: int, seed: int) -> dict:
    out = settings.artifacts
    out.mkdir(parents=True, exist_ok=True)
    df = generate(customers, seed)
    df.to_pickle(out / "transactions.pkl")
    x = replay(df)
    x.to_pickle(out / "features.pkl")
    return train(df, x, out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build"])
    p.add_argument("--customers", type=int, default=1500)
    p.add_argument("--seed", type=int, default=11)
    a = p.parse_args()
    print(json.dumps(build(a.customers, a.seed), indent=2))


if __name__ == "__main__":
    main()
