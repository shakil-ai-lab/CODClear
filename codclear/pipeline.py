"""End-to-end pipeline used by the app and by the tests."""
from __future__ import annotations

import io

import pandas as pd

from . import flags as fl
from . import matching as mt
from . import profit as pf


def read_table(file_or_path, name: str | None = None) -> pd.DataFrame:
    """Read CSV or Excel into strings (so cleaning controls all type conversion)."""
    name = (name or str(getattr(file_or_path, "name", file_or_path))).lower()
    if name.endswith((".xlsx", ".xls", ".xlsm")):
        return pd.read_excel(file_or_path, dtype=str)
    if hasattr(file_or_path, "read"):
        raw = file_or_path.read()
        if isinstance(raw, bytes):
            for enc in ("utf-8-sig", "latin-1"):
                try:
                    return pd.read_csv(io.StringIO(raw.decode(enc)), dtype=str)
                except UnicodeDecodeError:
                    continue
        return pd.read_csv(io.StringIO(raw), dtype=str)
    return pd.read_csv(file_or_path, dtype=str, encoding="utf-8-sig")


def run(orders_raw: pd.DataFrame, courier_raw: pd.DataFrame, order_map: dict, courier_map: dict,
        rate_card: dict | None = None, as_of=None, remit_days: int = 7, tolerance: float = 10.0) -> dict:
    orders, o_rep = mt.clean_orders(orders_raw, order_map)
    courier, c_rep = mt.clean_courier(courier_raw, courier_map)
    merged, m_rep = mt.match(orders, courier)

    if as_of is None:
        candidates = [merged["order_date"].max()]
        if merged["delivery_date"].notna().any():
            candidates.append(merged["delivery_date"].max())
        as_of = max(candidates)
    as_of = pd.Timestamp(as_of)
    if not rate_card or not rate_card.get("delivery"):
        rate_card = fl.default_rate_card(merged)

    flagged = fl.compute_flags(merged, rate_card, as_of, remit_days=remit_days, tolerance=tolerance)
    full = pf.add_profit(flagged)
    return {
        "orders": orders, "courier": courier, "merged": merged, "data": full,
        "reports": {"orders": o_rep, "courier": c_rep, "match": m_rep},
        "flag_table": fl.summarize_flags(full), "head": pf.headline(full),
        "by_category": pf.group_profit(full, "category"), "by_city": pf.group_profit(full, "city"),
        "by_courier": pf.group_profit(full, "courier"), "rate_card": rate_card, "as_of": as_of,
    }
