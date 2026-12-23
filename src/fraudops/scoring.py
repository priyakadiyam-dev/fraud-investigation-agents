"""Train, evaluate, explain and serve the fraud risk model."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraudops.features import FEATURES

REVIEW_COST = 12.0  # assumed analyst cost per alert, in dollars


def time_split(df: pd.DataFrame, train: float = 0.6, valid: float = 0.2):
    """Split on time, never randomly, so the model is judged on the future."""
    lo, hi = df["ts"].min(), df["ts"].max()
    a = lo + (hi - lo) * train
    b = lo + (hi - lo) * (train + valid)
    return df["ts"] < a, (df["ts"] >= a) & (df["ts"] < b), df["ts"] >= b


def net_saving(y, p, amount, threshold) -> float:
    """Fraud dollars caught minus review cost."""
    alert = p >= threshold
    return float(amount[alert & (y == 1)].sum() - REVIEW_COST * alert.sum())


def pick_threshold(y, p, amount) -> float:
    grid = np.unique(np.quantile(p, np.linspace(0.90, 0.9999, 400)))
    return float(max(grid, key=lambda t: net_saving(y, p, amount, t)))


def metrics(y, p, amount, threshold) -> dict[str, float]:
    alert = p >= threshold
    tp = int((alert & (y == 1)).sum())
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "threshold": float(threshold),
        "precision": tp / max(int(alert.sum()), 1),
        "recall": tp / max(int(y.sum()), 1),
        "alerts": int(alert.sum()),
        "fraud_dollars_caught_pct": float(amount[alert & (y == 1)].sum() / amount[y == 1].sum()),
        "net_saving": net_saving(y, p, amount, threshold),
    }


def _booster(weight: float) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=600, learning_rate=0.05, max_depth=5, min_child_weight=3,
        subsample=0.85, colsample_bytree=0.8, reg_lambda=2.0, scale_pos_weight=weight,
        eval_metric="aucpr", early_stopping_rounds=50, tree_method="hist", random_state=7,
        n_jobs=2,
    )


def train(df: pd.DataFrame, x: pd.DataFrame, out: Path) -> dict:
    """Compare candidates on validation, then report the winner once on test."""
    tr, va, te = time_split(df)
    y, amount = df["is_fraud"].to_numpy(), df["amount"].to_numpy()
    imbalance = float((y[tr] == 0).sum() / (y[tr] == 1).sum())

    linear = make_pipeline(StandardScaler(),
                           LogisticRegression(class_weight="balanced", max_iter=2000))
    linear.fit(x[tr], y[tr])
    candidates = {"logistic_regression": linear}
    for name, weight in [("xgboost", 1.0), ("xgboost_sqrt_weight", imbalance ** 0.5),
                         ("xgboost_full_weight", imbalance)]:
        model = _booster(weight)
        model.fit(x[tr], y[tr], eval_set=[(x[va], y[va])], verbose=False)
        candidates[name] = model

    report: dict = {"rows": len(df), "fraud_rate": float(y.mean()),
                    "test_rows": int(te.sum()), "test_fraud": int(y[te].sum()),
                    "validation": {}, "test": {}}
    thresholds = {}
    for name, model in candidates.items():
        p = model.predict_proba(x[va])[:, 1]
        thresholds[name] = pick_threshold(y[va], p, amount[va])
        report["validation"][name] = metrics(y[va], p, amount[va], thresholds[name])
    best = max((n for n in candidates if n.startswith("xgb")),
               key=lambda n: report["validation"][n]["pr_auc"])
    for name in ("logistic_regression", best):
        p = candidates[name].predict_proba(x[te])[:, 1]
        report["test"][name] = metrics(y[te], p, amount[te], thresholds[name])

    p = candidates[best].predict_proba(x[te])[:, 1]
    kind = df.loc[te, "typology"]
    report["selected"] = best
    report["test_recall_by_typology"] = {
        k: float((p[(kind == k).to_numpy()] >= thresholds[best]).mean())
        for k in sorted(kind.unique()) if k != "none"}

    out.mkdir(parents=True, exist_ok=True)
    candidates[best].get_booster().save_model(out / "model.json")
    (out / "model_meta.json").write_text(json.dumps(
        {"threshold": thresholds[best], "features": FEATURES, "version": f"{best}-v1"}, indent=2))
    (out / "model_report.json").write_text(json.dumps(report, indent=2))
    _log_mlflow(report, best, imbalance)
    return report


def _log_mlflow(report: dict, best: str, imbalance: float) -> None:
    """Log only when a tracking server or database is configured."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    import mlflow

    mlflow.set_experiment("fraud-risk-model")
    for name, m in report["validation"].items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"candidate": name, "selected": name == best,
                               "imbalance": round(imbalance, 1)})
            mlflow.log_metrics({f"val_{k}": v for k, v in m.items()})
            if name in report["test"]:
                mlflow.log_metrics({f"test_{k}": v for k, v in report["test"][name].items()})


class RiskModel:
    def __init__(self, path: Path):
        self.booster = xgb.Booster()
        self.booster.load_model(path / "model.json")
        meta = json.loads((path / "model_meta.json").read_text(encoding="utf-8"))
        self.threshold, self.version = meta["threshold"], meta["version"]
        if meta["features"] != FEATURES:
            raise ValueError("Model was trained on a different feature list; retrain it.")

    def _matrix(self, f: dict[str, float]) -> xgb.DMatrix:
        return xgb.DMatrix(np.array([[f[k] for k in FEATURES]], dtype=float),
                           feature_names=FEATURES)

    def _best(self) -> tuple[int, int]:
        n = self.booster.attr("best_iteration")
        return (0, int(n) + 1) if n is not None else (0, 0)

    def score(self, f: dict[str, float]) -> float:
        return float(self.booster.predict(self._matrix(f), iteration_range=self._best())[0])

    def explain(self, f: dict[str, float], top: int = 5) -> list[dict]:
        """Exact TreeSHAP contributions in log-odds, largest first."""
        c = self.booster.predict(self._matrix(f), pred_contribs=True,
                                 iteration_range=self._best())[0][:-1]
        order = np.argsort(-np.abs(c))[:top]
        return [{"feature": FEATURES[i], "value": round(float(f[FEATURES[i]]), 2),
                 "contribution": round(float(c[i]), 3)} for i in order]
