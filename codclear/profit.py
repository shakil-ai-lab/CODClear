"""Realised profit per order and by product category / city / courier."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_profit(df: pd.DataFrame) -> pd.DataFrame:
    """Realised profit uses what actually happened in cash terms.

    delivered : money remitted to the seller - product cost
    returned  : -(courier fee) and, if the parcel never came back, -(product cost)
    other     : not resolved yet -> NaN (excluded from profit)
    """
    d = df.copy()
    cost = d["product_cost"].fillna(0)
    matched = d["match_type"] != "none"
    deliv = matched & (d["courier_status"] == "Delivered")
    ret = matched & (d["courier_status"] == "Returned")

    d["outcome"] = np.select([deliv, ret], ["Delivered", "Returned"], default="Pending")
    d["realised_profit"] = np.nan
    d.loc[deliv, "realised_profit"] = d.loc[deliv, "amount_remitted"] - cost[deliv]
    lost_goods = ret & (d["return_received"] == "No")
    d.loc[ret, "realised_profit"] = -d.loc[ret, "courier_fee"] - np.where(lost_goods[ret], cost[ret], 0)
    d["realised_revenue"] = np.where(deliv, d["amount_remitted"], np.nan)
    return d


def group_profit(d: pd.DataFrame, by: str) -> pd.DataFrame:
    resolved = d[d["outcome"] != "Pending"]
    g = resolved.groupby(by).agg(
        orders=("order_id", "count"),
        delivered=("outcome", lambda s: int((s == "Delivered").sum())),
        returned=("outcome", lambda s: int((s == "Returned").sum())),
        revenue=("realised_revenue", "sum"),
        profit=("realised_profit", "sum"),
    ).reset_index()
    g["return_rate_%"] = (100 * g["returned"] / g["orders"]).round(1)
    g["profit_per_order"] = (g["profit"] / g["orders"]).round(0)
    return g.sort_values("profit", ascending=False).reset_index(drop=True)


def headline(d: pd.DataFrame) -> dict:
    resolved = d[d["outcome"] != "Pending"]
    n_del = int((resolved["outcome"] == "Delivered").sum())
    n_ret = int((resolved["outcome"] == "Returned").sum())
    return {
        "orders": int(len(d)),
        "resolved": int(len(resolved)),
        "delivered": n_del,
        "returned": n_ret,
        "pending": int((d["outcome"] == "Pending").sum()),
        "return_rate": (n_ret / len(resolved)) if len(resolved) else 0.0,
        "revenue": float(resolved["realised_revenue"].sum()),
        "profit": float(resolved["realised_profit"].sum()),
    }
