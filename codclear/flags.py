"""Reconciliation flags: find money that is missing, short or wrongly charged."""
from __future__ import annotations

import numpy as np
import pandas as pd

FLAG_ORDER = [  # priority when an order has several flags
    "MISSING_FROM_COURIER",
    "STATUS_MISMATCH",
    "UNPAID",
    "SHORT_PAID",
    "FEE_OVERCHARGE",
    "RETURN_NOT_RECEIVED",
]

FLAG_TEXT = {
    "UNPAID": "Delivered, but no money received",
    "SHORT_PAID": "Paid less than COD amount minus fee",
    "FEE_OVERCHARGE": "Courier fee higher than your rate card",
    "RETURN_NOT_RECEIVED": "Marked returned, but parcel never came back",
    "MISSING_FROM_COURIER": "Shipped, but not in courier statement",
    "STATUS_MISMATCH": "Your status and courier status disagree",
}


def default_rate_card(merged: pd.DataFrame) -> dict:
    """Infer a rate card from the data (most common fee per courier and outcome).

    Real sellers should type in their contract rates; this is a fallback.
    """
    card = {"delivery": {}, "return": {}}
    m = merged[merged["match_type"] != "none"]
    for kind, status in (("delivery", "Delivered"), ("return", "Returned")):
        sub = m[(m["courier_status"] == status) & (m["courier_fee"] > 0)]
        for courier, g in sub.groupby("courier"):
            card[kind][courier] = float(g["courier_fee"].mode().iloc[0])
    return card


def compute_flags(merged: pd.DataFrame, rate_card: dict, as_of: pd.Timestamp,
                  remit_days: int = 7, missing_days: int = 14, tolerance: float = 10.0) -> pd.DataFrame:
    df = merged.copy()
    as_of = pd.Timestamp(as_of)
    matched = df["match_type"] != "none"
    deliv = matched & (df["courier_status"] == "Delivered")
    ret = matched & (df["courier_status"] == "Returned")

    ref_date = df["delivery_date"].fillna(df["order_date"] + pd.Timedelta(days=5))
    age_since_delivery = (as_of - ref_date).dt.days
    age_since_order = (as_of - df["order_date"]).dt.days

    # fees per rate card
    df["expected_fee"] = np.nan
    for i, (courier, status) in enumerate(zip(df["courier"], df["courier_status"])):
        kind = "delivery" if status == "Delivered" else "return" if status == "Returned" else None
        if kind:
            df.iat[i, df.columns.get_loc("expected_fee")] = rate_card.get(kind, {}).get(courier, np.nan)
    fee_basis = df["expected_fee"].where(df["expected_fee"].notna(), df["courier_fee"])
    expected_remit = df["cod_amount"] - fee_basis

    flags = {k: pd.Series(False, index=df.index) for k in FLAG_ORDER}
    flags["MISSING_FROM_COURIER"] = (~matched) & (df["status"] != "Shipped") | ((~matched) & (age_since_order >= missing_days))
    flags["STATUS_MISMATCH"] = matched & (
        ((df["status"] == "Delivered") & (df["courier_status"] == "Returned"))
        | ((df["status"] == "Returned") & (df["courier_status"] == "Delivered"))
    )
    flags["UNPAID"] = deliv & (df["amount_remitted"] <= 0) & (age_since_delivery >= remit_days)
    flags["SHORT_PAID"] = deliv & (df["amount_remitted"] > 0) & (df["amount_remitted"] < expected_remit - tolerance)
    flags["FEE_OVERCHARGE"] = (deliv | ret) & df["expected_fee"].notna() & (df["courier_fee"] > df["expected_fee"] + tolerance)
    flags["RETURN_NOT_RECEIVED"] = ret & (df["return_received"] == "No")

    # a fee overcharge already explains a shortfall equal to the overcharge -> don't double count
    overcharge_amt = (df["courier_fee"] - df["expected_fee"]).clip(lower=0).fillna(0)
    shortfall = (expected_remit - df["amount_remitted"]).clip(lower=0)
    flags["SHORT_PAID"] &= ~(flags["FEE_OVERCHARGE"] & ((shortfall - overcharge_amt).abs() <= tolerance))
    # status mismatch where seller says delivered/returned incorrectly: UNPAID is expected too, keep only mismatch
    flags["UNPAID"] &= ~flags["STATUS_MISMATCH"]
    flags["SHORT_PAID"] &= ~flags["STATUS_MISMATCH"]

    amount = pd.Series(0.0, index=df.index)
    amt_by_flag = {
        "UNPAID": expected_remit,
        "SHORT_PAID": shortfall,
        "FEE_OVERCHARGE": overcharge_amt,
        "RETURN_NOT_RECEIVED": df["product_cost"].fillna(0),
        "MISSING_FROM_COURIER": df["cod_amount"],
        "STATUS_MISMATCH": (df["cod_amount"] - df["courier_fee"]).clip(lower=0),
    }
    flag_cols = []
    for name in FLAG_ORDER:
        df[f"flag_{name}"] = flags[name]
        flag_cols.append(f"flag_{name}")
    df["amount_at_risk"] = 0.0
    for name in FLAG_ORDER:  # amount of the highest-priority flag only (no double counting)
        mask = flags[name] & (df["amount_at_risk"] == 0)
        df.loc[mask, "amount_at_risk"] = amt_by_flag[name][mask].fillna(0)
    df["flags"] = df[flag_cols].apply(lambda r: ", ".join(c[5:] for c in flag_cols if r[c]), axis=1)
    primary = pd.Series("", index=df.index, dtype=object)
    for name in reversed(FLAG_ORDER):
        primary[flags[name]] = name
    df["primary_flag"] = primary
    df["is_flagged"] = df["flags"] != ""
    return df


def summarize_flags(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in FLAG_ORDER:
        sub = df[df[f"flag_{name}"]]
        rows.append({"Issue": name, "What it means": FLAG_TEXT[name], "Orders": len(sub),
                     "Money at stake (Rs)": float(sub["amount_at_risk"].sum()) if len(sub) else 0.0})
    return pd.DataFrame(rows)


def validate_against_truth(df: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Compare flags with the planted ground truth (synthetic data only)."""
    t = truth.set_index("Order ID")["planted_issue"]
    d = df.set_index("order_id")
    rows = []
    for name in FLAG_ORDER:
        actual = t.reindex(d.index).fillna("") == name
        predicted = d[f"flag_{name}"]
        tp = int((actual & predicted).sum())
        fp = int((~actual & predicted).sum())
        fn = int((actual & ~predicted).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if tp and prec == prec and rec == rec else 0.0
        rows.append({"Issue": name, "Planted": tp + fn, "Found (true)": tp, "False alarms": fp,
                     "Missed": fn, "Precision": prec, "Recall": rec, "F1": f1})
    return pd.DataFrame(rows)
