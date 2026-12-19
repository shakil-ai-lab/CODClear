"""Column mapping, cleaning and order <-> courier matching."""
from __future__ import annotations

import re
import warnings
from collections import Counter
from difflib import get_close_matches

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Column mapping
# ---------------------------------------------------------------------------
ORDER_FIELDS = {
    "order_id": ["orderid", "order", "orderno", "ordernumber", "id", "ref", "reference"],
    "order_date": ["orderdate", "date", "createdat", "orderdatetime", "created", "bookingdate"],
    "customer": ["customername", "customer", "name", "consignee", "consigneename", "buyer"],
    "phone": ["phone", "phoneno", "phonenumber", "mobile", "mobileno", "contact", "cell", "customerphone"],
    "city": ["city", "destinationcity", "customercity", "deliverycity", "town"],
    "category": ["productcategory", "category", "product", "producttype", "item", "productname"],
    "quantity": ["quantity", "qty", "pieces", "units"],
    "cod_amount": ["codamount", "cod", "amount", "orderamount", "total", "orderTotal".lower(), "price", "codvalue", "collectamount"],
    "product_cost": ["productcost", "cost", "costprice", "cogs", "purchasecost", "buyingprice"],
    "courier": ["courier", "couriername", "shippingcompany", "carrier", "shippedvia"],
    "tracking": ["trackingnumber", "trackingno", "tracking", "cn", "cnno", "cnnumber", "consignmentno", "awb", "trackingid"],
    "status": ["status", "orderstatus", "deliverystatus", "currentstatus"],
}
COURIER_FIELDS = {
    "tracking": ["trackingno", "trackingnumber", "tracking", "cn", "cnno", "cnnumber", "consignmentno", "awb", "trackingid"],
    "courier": ["courier", "couriername", "carrier"],
    "delivery_date": ["deliverydate", "date", "deliveredon", "deliveredat"],
    "courier_status": ["courierstatus", "status", "deliverystatus", "currentstatus", "shipmentstatus"],
    "cod_collected": ["codcollected", "collected", "codamount", "amountcollected", "codvalue"],
    "courier_fee": ["courierfee", "fee", "charges", "shippingcharges", "deliverycharges", "freight", "totalcharges"],
    "amount_remitted": ["amountremitted", "remitted", "paidamount", "netamount", "payoutamount", "amountpaid", "netpayable", "payable"],
    "remittance_date": ["remittancedate", "paymentdate", "paiddate", "payoutdate", "settlementdate"],
    "return_received": ["returnreceived", "returnrecd", "returnedreceived", "rtnreceived", "returnstatus"],
}
ORDER_REQUIRED = ["order_id", "order_date", "phone", "city", "category", "cod_amount", "courier", "tracking", "status"]
COURIER_REQUIRED = ["tracking", "courier_status", "courier_fee", "amount_remitted"]

LABELS = {
    "order_id": "Order ID", "order_date": "Order date", "customer": "Customer name", "phone": "Phone",
    "city": "City", "category": "Product / category", "quantity": "Quantity", "cod_amount": "COD amount",
    "product_cost": "Product cost (your cost)", "courier": "Courier", "tracking": "Tracking number",
    "status": "Order status", "delivery_date": "Delivery date", "courier_status": "Courier status",
    "cod_collected": "COD collected", "courier_fee": "Courier fee", "amount_remitted": "Amount remitted to you",
    "remittance_date": "Remittance date", "return_received": "Return received back?",
}


def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def auto_map(columns, fields: dict) -> dict:
    """Guess which uploaded column matches each logical field."""
    norm = {_norm_name(c): c for c in columns}
    used, out = set(), {}
    for field, syns in fields.items():
        out[field] = None
        for syn in syns:  # exact synonym match first
            if syn in norm and norm[syn] not in used:
                out[field] = norm[syn]
                used.add(norm[syn])
                break
    return out


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------
def to_num(s: pd.Series) -> pd.Series:
    """Parse amounts like '1,500', 'Rs. 1,500', 'PKR 2500.50', '-300' (first number in the text)."""
    num = s.astype(str).str.extract(r"(-?\d[\d,]*(?:\.\d+)?)")[0].str.replace(",", "", regex=False)
    return pd.to_numeric(num, errors="coerce")


def parse_dates(s: pd.Series) -> pd.Series:
    best = None
    for dayfirst in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
        if best is None or parsed.isna().sum() < best.isna().sum():
            best = parsed
    return best


def clean_tracking(s: pd.Series) -> pd.Series:
    return s.astype(str).str.upper().str.replace(r"[\s\-_]", "", regex=True).replace({"NAN": "", "NONE": ""})


def clean_phone(s: pd.Series) -> pd.Series:
    digits = s.astype(str).str.replace(r"\D", "", regex=True)
    digits = digits.str.replace(r"^0092", "92", regex=True)
    digits = digits.where(~digits.str.startswith("92") | (digits.str.len() < 12), "0" + digits.str[2:])
    digits = digits.where(~((digits.str.len() == 10) & digits.str.startswith("3")), "0" + digits)
    return digits


def clean_city(s: pd.Series, cutoff: float = 0.85) -> pd.Series:
    """Title-case, then merge spelling variants into the most frequent similar spelling."""
    base = s.astype(str).str.strip().str.title()
    counts = Counter(base)
    canonical: list[str] = []
    mapping = {}
    for value, _ in counts.most_common():  # most frequent first -> becomes the canonical spelling
        if value.lower() in ("nan", ""):
            mapping[value] = value
            continue
        hit = get_close_matches(value, canonical, n=1, cutoff=cutoff)
        if hit:
            mapping[value] = hit[0]
        else:
            canonical.append(value)
            mapping[value] = value
    return base.map(mapping)


def norm_seller_status(s: pd.Series) -> pd.Series:
    def f(x):
        x = str(x).lower()
        if any(k in x for k in ("cancel",)):
            return "Cancelled"
        if any(k in x for k in ("return", "rto", "refus", "undeliver")):
            return "Returned"
        if "deliver" in x:
            return "Delivered"
        return "Shipped"
    return s.map(f)


def norm_courier_status(s: pd.Series) -> pd.Series:
    def f(x):
        x = str(x).lower()
        if any(k in x for k in ("return", "rto", "refus", "undeliver")):
            return "Returned"
        if "deliver" in x:
            return "Delivered"
        return "In Transit"
    return s.map(f)


def norm_return_received(s: pd.Series) -> pd.Series:
    def f(x):
        x = str(x).strip().lower()
        if x.startswith(("y", "true", "1", "recei")):
            return "Yes"
        if x.startswith(("n", "false", "0")) and x != "nan":
            return "No"
        return ""
    return s.map(f)


# ---------------------------------------------------------------------------
# Build clean frames
# ---------------------------------------------------------------------------
def clean_orders(raw: pd.DataFrame, mapping: dict) -> tuple[pd.DataFrame, dict]:
    df = pd.DataFrame(index=raw.index)
    for field, col in mapping.items():
        if col is not None and col in raw.columns:
            df[field] = raw[col]
    report = {"rows_in": len(raw)}

    df["order_id"] = df["order_id"].astype(str).str.strip()
    df["order_date"] = parse_dates(df["order_date"])
    df["phone"] = clean_phone(df["phone"])
    df["city"] = clean_city(df["city"])
    df["category"] = df["category"].astype(str).str.strip().str.title()
    df["quantity"] = to_num(df["quantity"]).fillna(1) if "quantity" in df else 1
    df["cod_amount"] = to_num(df["cod_amount"])
    df["product_cost"] = to_num(df["product_cost"]) if "product_cost" in df else np.nan
    df["courier"] = df["courier"].astype(str).str.strip()
    df["tracking"] = clean_tracking(df["tracking"])
    df["status"] = norm_seller_status(df["status"])
    if "customer" not in df:
        df["customer"] = ""

    before = len(df)
    df = df.drop_duplicates(subset="order_id", keep="first")
    report["duplicates_removed"] = before - len(df)
    bad = df["order_date"].isna() | df["cod_amount"].isna()
    report["rows_dropped_bad_values"] = int(bad.sum())
    df = df[~bad]
    report["cancelled_excluded"] = int((df["status"] == "Cancelled").sum())
    df = df[df["status"] != "Cancelled"].reset_index(drop=True)
    report["city_variants_fixed"] = int(raw[mapping["city"]].astype(str).str.strip().str.title().nunique() - df["city"].nunique())
    report["rows_out"] = len(df)
    return df, report


def clean_courier(raw: pd.DataFrame, mapping: dict) -> tuple[pd.DataFrame, dict]:
    df = pd.DataFrame(index=raw.index)
    for field, col in mapping.items():
        if col is not None and col in raw.columns:
            df[field] = raw[col]
    report = {"rows_in": len(raw)}
    df["tracking"] = clean_tracking(df["tracking"])
    df["courier_status"] = norm_courier_status(df["courier_status"])
    df["courier_fee"] = to_num(df["courier_fee"]).fillna(0)
    df["amount_remitted"] = to_num(df["amount_remitted"]).fillna(0)
    df["cod_collected"] = to_num(df["cod_collected"]).fillna(0) if "cod_collected" in df else np.nan
    df["delivery_date"] = parse_dates(df["delivery_date"]) if "delivery_date" in df else pd.NaT
    df["remittance_date"] = parse_dates(df["remittance_date"]) if "remittance_date" in df else pd.NaT
    df["return_received"] = norm_return_received(df["return_received"]) if "return_received" in df else ""
    if "courier" not in df:
        df["courier"] = ""
    before = len(df)
    df = df[df["tracking"] != ""].drop_duplicates(subset="tracking", keep="last").reset_index(drop=True)
    report["duplicates_removed"] = before - len(df)
    report["rows_out"] = len(df)
    return df, report


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
def match(orders: pd.DataFrame, courier: pd.DataFrame, fuzzy_cutoff: float = 0.9) -> tuple[pd.DataFrame, dict]:
    """Exact tracking-number join, then fuzzy fallback for typos on leftovers."""
    c = courier.rename(columns={"courier": "courier_stmt"})
    merged = orders.merge(c, on="tracking", how="left", indicator=True)
    merged["match_type"] = np.where(merged["_merge"] == "both", "exact", "none")
    merged = merged.drop(columns="_merge")
    exact = int((merged["match_type"] == "exact").sum())

    used = set(merged.loc[merged["match_type"] == "exact", "tracking"])
    leftover = [t for t in c["tracking"].unique() if t not in used]
    fuzzy = 0
    if leftover:
        lookup = c.set_index("tracking")
        for idx in merged.index[merged["match_type"] == "none"]:
            t = merged.at[idx, "tracking"]
            if not t:
                continue
            hit = get_close_matches(t, leftover, n=1, cutoff=fuzzy_cutoff)
            if hit:
                row = lookup.loc[hit[0]]
                for col in lookup.columns:
                    merged.at[idx, col] = row[col]
                merged.at[idx, "match_type"] = "fuzzy"
                leftover.remove(hit[0])
                fuzzy += 1
    stmt_only = len(leftover)
    info = {"orders": len(merged), "exact": exact, "fuzzy": fuzzy,
            "unmatched_orders": int((merged["match_type"] == "none").sum()),
            "statement_rows_without_order": stmt_only}
    merged["courier_status"] = merged["courier_status"].fillna("")
    for col in ("courier_fee", "amount_remitted", "cod_collected"):
        merged[col] = merged[col].fillna(0)
    merged["return_received"] = merged["return_received"].fillna("")
    return merged, info
