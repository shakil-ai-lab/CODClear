"""Synthetic COD order + courier statement generator with planted errors.

The generator returns ground-truth labels (``planted_issue``) so the flagging
logic can be validated: we know exactly which orders were corrupted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CITIES = {
    # city: (weight, return-risk offset)
    "Lahore": (0.24, -0.10),
    "Karachi": (0.22, 0.00),
    "Islamabad": (0.10, -0.15),
    "Rawalpindi": (0.07, -0.05),
    "Faisalabad": (0.08, 0.10),
    "Multan": (0.06, 0.15),
    "Peshawar": (0.06, 0.25),
    "Quetta": (0.03, 0.45),
    "Sialkot": (0.04, 0.00),
    "Gujranwala": (0.05, 0.05),
    "Hyderabad": (0.05, 0.20),
}

# category: (weight, price_low, price_high, cost_ratio, return-risk offset)
CATEGORIES = {
    "Clothing": (0.30, 1500, 6000, 0.55, 0.25),
    "Footwear": (0.15, 2500, 8000, 0.60, 0.20),
    "Beauty": (0.18, 800, 4000, 0.45, -0.10),
    "Accessories": (0.15, 600, 3500, 0.40, 0.00),
    "Home": (0.12, 1500, 9000, 0.60, -0.05),
    "Electronics": (0.10, 3000, 25000, 0.78, 0.10),
}

COURIERS = {
    # courier: (weight, delivery fee, return fee, return-risk offset)
    "TCS": (0.35, 250, 150, -0.05),
    "Leopards": (0.30, 220, 130, 0.00),
    "PostEx": (0.20, 200, 120, 0.05),
    "Trax": (0.15, 210, 125, 0.08),
}

FIRST = ["Ali", "Ahmed", "Usman", "Hassan", "Bilal", "Zain", "Hamza", "Fatima", "Ayesha", "Sana",
         "Maryam", "Hira", "Noor", "Iqra", "Saad", "Umar", "Areeba", "Zara", "Imran", "Kashif"]
LAST = ["Khan", "Malik", "Butt", "Sheikh", "Raza", "Ahmed", "Hussain", "Qureshi", "Siddiqui", "Chaudhry"]

PLANTED = [
    "UNPAID",
    "SHORT_PAID",
    "FEE_OVERCHARGE",
    "RETURN_NOT_RECEIVED",
    "MISSING_FROM_COURIER",
    "STATUS_MISMATCH",
]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate(n_orders: int = 5000, seed: int = 42, days: int = 150,
             issue_rate: float = 0.06) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (orders_df, courier_df, rate_card).

    Orders use deliberately *messy seller-style* values (mixed phone formats,
    city spelling variants, tracking numbers with spaces/lower case) so the
    cleaning step has real work to do.
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-07-01")
    end_of_data = start + pd.Timedelta(days=days)

    # ---- customers (some repeat buyers) ---------------------------------
    n_customers = int(n_orders * 0.4)
    cust_phone = [f"03{rng.integers(0, 5)}{rng.integers(0, 10)}{rng.integers(1_000_000, 9_999_999)}"
                  for _ in range(n_customers)]
    cust_name = [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(n_customers)]
    # a few customers are chronic returners
    cust_bad = rng.random(n_customers) < 0.10
    cust_idx = rng.integers(0, n_customers, n_orders)

    dates = start + pd.to_timedelta(np.sort(rng.integers(0, days * 24 * 60, n_orders)), unit="m")

    city_names = list(CITIES)
    city = rng.choice(city_names, n_orders, p=np.array([CITIES[c][0] for c in city_names]) / sum(CITIES[c][0] for c in city_names))
    cat_names = list(CATEGORIES)
    cat = rng.choice(cat_names, n_orders, p=np.array([CATEGORIES[c][0] for c in cat_names]))
    cour_names = list(COURIERS)
    courier = rng.choice(cour_names, n_orders, p=np.array([COURIERS[c][0] for c in cour_names]))

    price = np.array([rng.uniform(CATEGORIES[c][1], CATEGORIES[c][2]) for c in cat])
    price = (np.round(price / 50) * 50).astype(int)
    qty = rng.choice([1, 1, 1, 2, 3], n_orders)
    cod_amount = price * qty
    cost = np.array([CATEGORIES[c][3] for c in cat]) * price * qty * rng.uniform(0.9, 1.1, n_orders)
    cost = np.round(cost).astype(int)

    # ---- true return probability (the signal the ML model must learn) ----
    logit = (-1.55
             + 2.2 * (np.array([CITIES[c][1] for c in city])
                      + np.array([CATEGORIES[c][4] for c in cat])
                      + np.array([COURIERS[c][3] for c in courier]))
             + 0.00006 * (np.minimum(cod_amount, 15000) - 4000)
             + 2.0 * cust_bad[cust_idx]
             + 0.15 * (qty > 1)
             + rng.normal(0, 0.25, n_orders))
    p_return = _sigmoid(logit)
    returned = rng.random(n_orders) < p_return

    # orders in the last 10 days are still in transit/pending
    pending = dates > (end_of_data - pd.Timedelta(days=10))

    del_fee_card = {c: COURIERS[c][1] for c in COURIERS}
    ret_fee_card = {c: COURIERS[c][2] for c in COURIERS}

    # ---- courier statement ----------------------------------------------
    tracking = np.array([f"{c[:2].upper()}{rng.integers(10_000_000, 99_999_999)}" for c in courier])
    # guarantee uniqueness
    seen, tr = set(), []
    for i, t in enumerate(tracking):
        while t in seen:
            t = f"{courier[i][:2].upper()}{rng.integers(10_000_000, 99_999_999)}"
        seen.add(t)
        tr.append(t)
    tracking = np.array(tr)

    c_status = np.where(pending, "In Transit", np.where(returned, "Returned", "Delivered"))
    fee = np.where(returned,
                   [ret_fee_card[c] for c in courier],
                   [del_fee_card[c] for c in courier]).astype(float)
    fee = np.where(pending, 0, fee)
    cod_collected = np.where(c_status == "Delivered", cod_amount, 0).astype(float)
    remitted = np.where(c_status == "Delivered", cod_amount - fee, 0).astype(float)
    ret_received = np.where(c_status == "Returned", "Yes", "")
    delivery_date = dates + pd.to_timedelta(rng.integers(2, 7, n_orders), unit="D")
    remit_date = delivery_date + pd.to_timedelta(rng.integers(3, 8, n_orders), unit="D")

    planted = np.array([""] * n_orders, dtype=object)
    seller_status = np.where(pending, "Shipped", np.where(returned, "Returned", "Delivered")).astype(object)

    # ---- plant errors -----------------------------------------------------
    # plant errors only on orders old enough that a remittance should have arrived
    old = dates <= (end_of_data - pd.Timedelta(days=30))
    eligible_del = np.where((c_status == "Delivered") & old)[0]
    eligible_ret = np.where((c_status == "Returned") & old)[0]
    eligible_all = np.where((~pending) & old)[0]
    n_issues = int(n_orders * issue_rate)
    per = (max(1, n_issues // len(PLANTED)) if issue_rate > 0 else 0)

    def pick(pool, k):
        pool = [i for i in pool if planted[i] == ""]
        k = min(k, len(pool))
        return rng.choice(pool, k, replace=False) if k else np.array([], dtype=int)

    for i in pick(eligible_del, per):  # delivered but never remitted
        remitted[i] = 0
        remit_date = remit_date.copy()
        planted[i] = "UNPAID"
    for i in pick(eligible_del, per):  # remitted less than owed
        remitted[i] = remitted[i] - rng.choice([100, 150, 200, 300, 500])
        planted[i] = "SHORT_PAID"
    for i in pick(eligible_del, per):  # courier charged more than rate card
        extra = rng.choice([60, 80, 100, 150])
        fee[i] += extra
        remitted[i] -= extra
        planted[i] = "FEE_OVERCHARGE"
    for i in pick(eligible_ret, per):  # parcel returned but never received back
        ret_received[i] = "No"
        planted[i] = "RETURN_NOT_RECEIVED"
    missing_idx = pick(eligible_all, per)  # shipped but absent from the statement
    for i in missing_idx:
        planted[i] = "MISSING_FROM_COURIER"
    for i in pick(eligible_ret, per):  # seller thinks delivered, courier says returned
        seller_status[i] = "Delivered"
        planted[i] = "STATUS_MISMATCH"

    # ---- build seller order sheet (messy on purpose) -----------------------
    def messy_phone(p: str) -> str:
        r = rng.random()
        if r < 0.45:
            return p
        if r < 0.70:
            return "+92" + p[1:]
        if r < 0.85:
            return "92" + p[1:]
        return p[:4] + "-" + p[4:]

    def messy_city(c: str) -> str:
        r = rng.random()
        if r < 0.7:
            return c
        if r < 0.85:
            return c.upper()
        if r < 0.93:
            return c.lower() + " "
        return {"Lahore": "Lahor", "Karachi": "Karchi", "Islamabad": "Islamabd"}.get(c, c)

    def messy_track(t: str) -> str:
        r = rng.random()
        if r < 0.75:
            return t
        if r < 0.88:
            return t.lower()
        return " " + t[:2] + " " + t[2:] + " "

    orders = pd.DataFrame({
        "Order ID": [f"ORD-{10000 + i}" for i in range(n_orders)],
        "Order Date": dates.strftime("%Y-%m-%d %H:%M"),
        "Customer Name": [cust_name[j] for j in cust_idx],
        "Phone": [messy_phone(cust_phone[j]) for j in cust_idx],
        "City": [messy_city(c) for c in city],
        "Product Category": cat,
        "Quantity": qty,
        "COD Amount": cod_amount,
        "Product Cost": cost,
        "Courier": courier,
        "Tracking Number": [messy_track(t) for t in tracking],
        "Status": seller_status,
    })
    # a handful of duplicate order rows (double-entry)
    dup = orders.sample(max(3, n_orders // 400), random_state=seed)
    orders = pd.concat([orders, dup], ignore_index=True)

    courier_df = pd.DataFrame({
        "Tracking No": tracking,
        "Courier": courier,
        "Delivery Date": delivery_date.strftime("%Y-%m-%d"),
        "Courier Status": c_status,
        "COD Collected": cod_collected,
        "Courier Fee": fee,
        "Amount Remitted": remitted,
        "Remittance Date": np.where(remitted > 0, remit_date.strftime("%Y-%m-%d"), ""),
        "Return Received": ret_received,
    })
    courier_df = courier_df.drop(index=missing_idx).reset_index(drop=True)
    courier_df = courier_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # ground truth keyed by order id (kept separate from the seller sheet)
    truth = pd.DataFrame({"Order ID": [f"ORD-{10000 + i}" for i in range(n_orders)], "planted_issue": planted,
                          "true_return_prob": p_return})
    rate_card = {"delivery": del_fee_card, "return": ret_fee_card}
    return orders, courier_df, {"rate_card": rate_card, "truth": truth, "as_of": str(end_of_data.date())}
