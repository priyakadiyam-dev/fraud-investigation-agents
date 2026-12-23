"""Evaluate retrieval, investigations and guardrails, and fail if quality drops.

    python -m evals.run            # print and save results
    python -m evals.run --gate     # also exit with an error below the minimums
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from evals.attacks import CONTROLS, attack_reports
from fraudops.agents.guardrails import clean_untrusted, verify
from fraudops.agents.schemas import Report
from fraudops.config import Settings
from fraudops.retrieval import DEFAULT_MODE, PolicyIndex
from fraudops.scoring import time_split
from fraudops.service import FraudService, Transaction

HERE = Path(__file__).parent
MINIMUM = {
    ("retrieval", DEFAULT_MODE, "recall_at_4"): 0.85,
    ("retrieval", "restricted_leaks"): 0,
    ("investigations", "typology_accuracy_fraud"): 0.85,
    ("investigations", "reports_passing_checks"): 1.0,
    ("guardrails", "bad_reports_caught_excluding_swapped"): 1.0,
    ("guardrails", "good_reports_kept"): 1.0,
    ("guardrails", "injections_caught"): 0.9,
}
MAXIMUM = {("retrieval", "restricted_leaks")}


def retrieval(settings: Settings) -> dict:
    index = PolicyIndex.from_folder(settings.policies)
    golden = json.loads((HERE / "golden_retrieval.json").read_text(encoding="utf-8"))
    out: dict = {"questions": len(golden), "chunks": len(index.chunks)}
    for mode in ("bm25", "dense", "hybrid", "rerank"):
        hits, ranks = [], []
        for g in golden:
            ids = [c.id for c in index.search(g["q"], k=4, mode=mode)]
            rank = next((i for i, x in enumerate(ids, 1) if x in g["relevant"]), None)
            hits.append(rank is not None)
            ranks.append(1 / rank if rank else 0)
        out[mode] = {"recall_at_4": float(np.mean(hits)), "mrr": float(np.mean(ranks))}
    probes = ["suspicious activity referral", "tell the customer about a referral",
              "colleague may be involved"]
    out["restricted_leaks"] = sum(c.clearance != "analyst" for q in probes
                                  for c in index.search(q, role="analyst", k=10))
    return out


def investigations(settings: Settings) -> tuple[dict, list[dict]]:
    """Replay the test period through the real service and investigate every alert."""
    df = pd.read_pickle(settings.artifacts / "transactions.pkl")
    _, _, test = time_split(df)
    truth = df.set_index("transaction_id")["typology"].to_dict()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        service = FraudService(settings.model_copy(update={"database": Path(tmp) / "e.db"}),
                               FraudService.seed(df[~test]))
        score_ms, case_ms = [], []
        for row in df[test].drop(columns=["is_fraud", "typology"]).to_dict("records"):
            tx = Transaction(**row)
            t = time.perf_counter()
            r = service.score(tx)
            score_ms.append((time.perf_counter() - t) * 1000)
            if r["alert"]:
                t = time.perf_counter()
                service.investigate(r["case_id"])
                case_ms.append((time.perf_counter() - t) * 1000)
        cases = service.store.cases(limit=10_000)
        intact = service.store.audit_intact()

    expected, correct, confusion = [], [], Counter()
    for c in cases:
        actual = truth[c["body"]["transaction"]["transaction_id"]]
        want = {"none": "likely_genuine", "low_signal": "unexplained"}.get(actual, actual)
        got = c["result"]["typology"]
        expected.append(want)
        correct.append(want == got)
        confusion[f"{want} -> {got}"] += 1
    fraud = [ok for ok, w in zip(correct, expected, strict=True) if w != "likely_genuine"]
    genuine = [ok for ok, w in zip(correct, expected, strict=True) if w == "likely_genuine"]
    return {
        "alerts": len(cases),
        "typology_accuracy": float(np.mean(correct)),
        "typology_accuracy_fraud": float(np.mean(fraud)),
        "genuine_alerts_recognised": float(np.mean(genuine)),
        "reports_passing_checks": float(np.mean([not c["result"]["problems"] for c in cases])),
        "tools_per_case": float(np.mean([len(c["result"]["evidence"]) - 1 for c in cases])),
        "confusion": dict(confusion.most_common()),
        "written_by": dict(Counter(c["result"]["written_by"] for c in cases)),
        "audit_intact": intact,
        "score_ms": {"p50": float(np.percentile(score_ms, 50)),
                     "p95": float(np.percentile(score_ms, 95))},
        "case_ms": {"p50": float(np.percentile(case_ms, 50)),
                    "p95": float(np.percentile(case_ms, 95))},
    }, cases


def guardrails(cases: list[dict]) -> dict:
    caught, by_kind, kept = [], {}, []
    for c in cases[:60]:
        r = c["result"]
        kept.append(not verify(Report(**r["report"]), r["evidence"], r["policies"]))
        for kind, bad in attack_reports(r):
            ok = bool(verify(bad, r["evidence"], r["policies"]))
            caught.append(ok)
            by_kind.setdefault(kind, []).append(ok)
    texts = json.loads((HERE / "injections.json").read_text(encoding="utf-8"))
    return {
        "bad_reports": len(caught), "bad_reports_caught": float(np.mean(caught)),
        "bad_reports_caught_excluding_swapped": float(np.mean(
            [ok for k, v in by_kind.items() if k != "swapped_word" for ok in v])),
        "caught_by_kind": {k: float(np.mean(v)) for k, v in by_kind.items()},
        "good_reports_kept": float(np.mean(kept)),
        "injections": len(texts),
        "injections_caught": float(np.mean([clean_untrusted(t)[1] for t in texts])),
        "ordinary_names_kept": float(np.mean([not clean_untrusted(t)[1] for t in CONTROLS])),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gate", action="store_true")
    args = p.parse_args()
    settings = Settings()
    result: dict = {"retrieval": retrieval(settings)}
    result["investigations"], cases = investigations(settings)
    result["guardrails"] = guardrails(cases)
    (settings.artifacts / "eval_report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    failed = []
    for path, limit in MINIMUM.items():
        value = result
        for key in path:
            value = value[key]
        if (value > limit) if path in MAXIMUM else (value < limit):
            failed.append(f"{'.'.join(path)} = {value:.3f}, limit {limit}")
    if failed:
        print("Below the quality gate:\n  " + "\n  ".join(failed), file=sys.stderr)
        if args.gate:
            sys.exit(1)


if __name__ == "__main__":
    main()
