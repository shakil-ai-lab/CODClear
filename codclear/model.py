"""Return-risk model with a leakage-safe, time-based evaluation.

Rules that keep the evaluation honest:
* Features use only information known when the order was placed (city, category,
  courier, amount, quantity, weekday/hour, and the customer's *earlier resolved* history).
* Train/test split is by time (never random), with a gap so that training labels
  would really have been known at the cut-off date.
* Model choice is made on a validation slice inside the training period, not on the test set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CAT_FEATURES = ["city", "category", "courier"]
NUM_FEATURES = ["cod_amount", "quantity", "weekday", "hour", "prior_orders", "prior_return_rate"]
FEATURES = CAT_FEATURES + NUM_FEATURES
RESOLVE_DAYS = 10  # outcomes are assumed known this many days after the order date


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    """Add features. Customer history only counts orders already resolved before this order."""
    x = d.copy().sort_values("order_date").reset_index(drop=True)
    x["weekday"] = x["order_date"].dt.weekday
    x["hour"] = x["order_date"].dt.hour
    x["is_return"] = (x["outcome"] == "Returned").astype(int)
    x["resolved"] = x["outcome"] != "Pending"

    prior_n = np.zeros(len(x))
    prior_r = np.zeros(len(x))
    for phone, idx in x.groupby("phone").groups.items():
        if not phone or len(idx) < 2:
            continue
        idx = np.array(idx)
        times = x.loc[idx, "order_date"].values
        res = x.loc[idx, "resolved"].values
        ret = x.loc[idx, "is_return"].values
        known_at = times + np.timedelta64(RESOLVE_DAYS, "D")
        for k, i in enumerate(idx):
            mask = (known_at < times[k]) & res
            n = int(mask.sum())
            prior_n[i] = n
            prior_r[i] = ret[mask].mean() if n else 0.0
    x["prior_orders"] = prior_n
    x["prior_return_rate"] = prior_r
    return x


def _pipeline(kind: str) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ("num", StandardScaler(), NUM_FEATURES),
    ])
    if kind == "logistic":
        clf = LogisticRegression(max_iter=1000, C=1.0)
    else:
        clf = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=200,
                                             l2_regularization=1.0, random_state=0)
    return Pipeline([("pre", pre), ("clf", clf)])


def _metrics(y, p, base_rate) -> dict:
    out = {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "brier_baseline": float(brier_score_loss(y, np.full(len(y), base_rate))),
    }
    k = max(1, int(round(0.2 * len(y))))
    top = np.argsort(-p)[:k]
    out["precision_top20"] = float(np.asarray(y)[top].mean())
    out["recall_top20"] = float(np.asarray(y)[top].sum() / max(np.asarray(y).sum(), 1))
    out["lift_top20"] = out["precision_top20"] / max(base_rate, 1e-9)
    return out


def calibration_table(y, p, bins: int = 5) -> pd.DataFrame:
    t = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    t["bin"] = pd.qcut(t["p"].rank(method="first"), bins, labels=False)
    g = t.groupby("bin").agg(orders=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")).reset_index()
    g["bin"] = g["bin"] + 1
    return g


def train_and_evaluate(d: pd.DataFrame, min_rows: int = 200) -> dict:
    """d: output of add_profit (with outcome). Returns dict with model, metrics, scored pending orders."""
    x = build_features(d)
    res = x[x["resolved"]].copy()
    if len(res) < min_rows or res["is_return"].sum() < 20 or (len(res) - res["is_return"].sum()) < 20:
        return {"ok": False, "reason": f"Need at least {min_rows} resolved orders with 20+ returns and 20+ deliveries "
                                       f"(found {len(res)} resolved, {int(res['is_return'].sum())} returns)."}

    cutoff = res["order_date"].quantile(0.7)
    train = res[res["order_date"] <= cutoff - pd.Timedelta(days=RESOLVE_DAYS)]
    test = res[res["order_date"] > cutoff]
    if len(train) < 100 or len(test) < 50 or train["is_return"].nunique() < 2 or test["is_return"].nunique() < 2:
        return {"ok": False, "reason": "Not enough orders on each side of the time split to evaluate fairly."}

    # model selection on a validation slice at the end of the training period
    v_cut = train["order_date"].quantile(0.75)
    fit_part = train[train["order_date"] <= v_cut - pd.Timedelta(days=RESOLVE_DAYS)]
    val_part = train[train["order_date"] > v_cut]
    val_scores = {}
    for kind in ("logistic", "boosting"):
        try:
            m = _pipeline(kind).fit(fit_part[FEATURES], fit_part["is_return"])
            val_scores[kind] = float(roc_auc_score(val_part["is_return"], m.predict_proba(val_part[FEATURES])[:, 1]))
        except Exception:
            val_scores[kind] = float("nan")
    chosen = max(val_scores, key=lambda k: -1 if val_scores[k] != val_scores[k] else val_scores[k])

    base_rate = float(train["is_return"].mean())
    results = {"baseline (average return rate)": _metrics(test["is_return"], np.full(len(test), base_rate), base_rate)}
    results["baseline (average return rate)"]["roc_auc"] = 0.5
    fitted = {}
    for kind in ("logistic", "boosting"):
        m = _pipeline(kind).fit(train[FEATURES], train["is_return"])
        fitted[kind] = m
        results[kind] = _metrics(test["is_return"], m.predict_proba(test[FEATURES])[:, 1], base_rate)
    test_p = fitted[chosen].predict_proba(test[FEATURES])[:, 1]

    imp = permutation_importance(fitted[chosen], test[FEATURES], test["is_return"], scoring="roc_auc",
                                 n_repeats=3, random_state=0)
    importance = pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean}).sort_values("importance", ascending=False)

    # final model: refit the chosen type on all resolved orders, then score pending ones
    final = _pipeline(chosen).fit(res[FEATURES], res["is_return"])
    pending = x[~x["resolved"]].copy()
    if len(pending):
        pending["return_risk"] = final.predict_proba(pending[FEATURES])[:, 1]
        overall = float(res["is_return"].mean())
        pending["risk_band"] = np.select([pending["return_risk"] >= 2 * overall, pending["return_risk"] >= overall],
                                         ["High", "Medium"], default="Low")
    return {
        "ok": True, "chosen": chosen, "val_auc": val_scores, "metrics": pd.DataFrame(results).T,
        "calibration": calibration_table(test["is_return"], test_p), "importance": importance,
        "pending": pending, "train_rows": len(train), "test_rows": len(test), "cutoff": cutoff,
        "base_rate": base_rate, "overall_rate": float(res["is_return"].mean()), "final_model": final,
    }


def score_new_orders(model, orders_clean: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Score a fresh batch of (not yet shipped) orders using customer history from `history`."""
    h = history.copy()
    new = orders_clean.copy()
    new["outcome"] = "Pending"
    new["match_type"] = "none"
    combined = pd.concat([h, new], ignore_index=True)
    feats = build_features(combined)
    ids = set(new["order_id"])
    out = feats[feats["order_id"].isin(ids)].copy()
    out["return_risk"] = model.predict_proba(out[FEATURES])[:, 1]
    return out
