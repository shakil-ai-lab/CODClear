"""CODClear — COD reconciliation, profit and return-risk tool for small online sellers.

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import re

import pandas as pd
import plotly.express as px
import streamlit as st

from codclear import flags as fl
from codclear import generator, model, pipeline, summary
from codclear import matching as mt

st.set_page_config(page_title="CODClear", page_icon="💸", layout="wide")

ACCENT = "#1f6feb"
WARN = "#d1242f"
GOOD = "#1a7f37"

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; max-width: 1250px;}
    [data-testid="stMetricValue"] {font-size: 1.55rem;}
    .urdu {direction: rtl; text-align: right; font-size: 1.1rem; line-height: 2.0;
           font-family: 'Noto Nastaliq Urdu','Jameel Noori Nastaleeq','Segoe UI',Tahoma,sans-serif;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def md_to_html(md: str) -> str:
    """Tiny markdown -> HTML (bold, bullets, paragraphs) so Urdu can be shown right-to-left."""
    out = []
    for block in md.split("\n\n"):
        block = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", block)
        if block.startswith("- "):
            out.append("<ul><li>" + block[2:] + "</li></ul>")
        else:
            out.append(f"<p>{block}</p>")
    return "".join(out)


@st.cache_data(show_spinner=False)
def make_sample(n_orders: int, seed: int):
    o, c, meta = generator.generate(n_orders=n_orders, seed=seed)
    return o, c, meta


@st.cache_data(show_spinner="Cleaning, matching and checking your files...")
def run_pipeline(orders_raw, courier_raw, order_map_json, courier_map_json, rate_json, as_of, remit_days, tol):
    rc = json.loads(rate_json) if rate_json else None
    return pipeline.run(orders_raw, courier_raw, json.loads(order_map_json), json.loads(courier_map_json),
                        rate_card=rc, as_of=as_of, remit_days=remit_days, tolerance=tol)


@st.cache_data(show_spinner="Training return-risk models (time-based split)...")
def run_model(data: pd.DataFrame):
    return model.train_and_evaluate(data)


def to_excel(res: dict, summary_en: str) -> bytes:
    d = res["data"]
    cols = ["order_id", "order_date", "customer", "phone", "city", "category", "courier", "tracking",
            "status", "courier_status", "cod_amount", "courier_fee", "amount_remitted", "flags", "amount_at_risk"]
    cols = [c for c in cols if c in d.columns]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame({"CODClear summary": summary_en.replace("**", "").split("\n\n")}).to_excel(xw, "Summary", index=False)
        res["flag_table"].to_excel(xw, "Issue totals", index=False)
        d[d["is_flagged"]][cols].to_excel(xw, "All flagged orders", index=False)
        for courier, g in d[d["is_flagged"]].groupby("courier"):
            g[cols].to_excel(xw, f"Claim - {courier}"[:31], index=False)
        res["by_category"].to_excel(xw, "Profit by category", index=False)
        res["by_city"].to_excel(xw, "Profit by city", index=False)
        res["by_courier"].to_excel(xw, "Profit by courier", index=False)
    return buf.getvalue()


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


# ----------------------------------------------------------------------------
# header + sidebar
# ----------------------------------------------------------------------------
st.title("💸 CODClear")
st.caption("Find the money your courier owes you, see your real profit, and spot risky orders before you ship. "
           "Built for small Pakistani online sellers who work from spreadsheets.")

with st.sidebar:
    st.header("1. Your data")
    source = st.radio("Data source", ["Sample data (demo)", "Upload my files"], label_visibility="collapsed")

    truth = None
    meta = None
    if source == "Sample data (demo)":
        n_orders = st.slider("Number of orders", 1000, 10000, 5000, step=500)
        seed = st.number_input("Random seed", 0, 9999, 42)
        orders_raw, courier_raw, meta = make_sample(int(n_orders), int(seed))
        truth = meta["truth"]
        st.caption("Synthetic orders with deliberately messy phone numbers, city spellings and tracking numbers, "
                   "plus 6 kinds of planted courier errors.")
    else:
        up_o = st.file_uploader("Your order sheet (CSV / Excel)", type=["csv", "xlsx", "xls"])
        up_c = st.file_uploader("Courier payment statement (CSV / Excel)", type=["csv", "xlsx", "xls"])
        if not up_o or not up_c:
            st.info("Upload both files, or switch to sample data to try the tool.")
            st.stop()
        try:
            orders_raw = pipeline.read_table(up_o, up_o.name)
            courier_raw = pipeline.read_table(up_c, up_c.name)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read a file: {e}")
            st.stop()

    order_map = mt.auto_map(orders_raw.columns, mt.ORDER_FIELDS)
    courier_map = mt.auto_map(courier_raw.columns, mt.COURIER_FIELDS)

    with st.expander("Column mapping (check this for your own files)", expanded=(source != "Sample data (demo)")):
        opts_o = [None] + list(orders_raw.columns)
        opts_c = [None] + list(courier_raw.columns)
        st.markdown("**Order sheet**")
        for f in mt.ORDER_FIELDS:
            cur = order_map.get(f)
            order_map[f] = st.selectbox(mt.LABELS[f] + (" *" if f in mt.ORDER_REQUIRED else ""), opts_o,
                                        index=opts_o.index(cur) if cur in opts_o else 0, key=f"om_{f}")
        st.markdown("**Courier statement**")
        for f in mt.COURIER_FIELDS:
            cur = courier_map.get(f)
            courier_map[f] = st.selectbox(mt.LABELS[f] + (" *" if f in mt.COURIER_REQUIRED else ""), opts_c,
                                          index=opts_c.index(cur) if cur in opts_c else 0, key=f"cm_{f}")

    missing = [mt.LABELS[f] for f in mt.ORDER_REQUIRED if not order_map.get(f)] + \
              [mt.LABELS[f] + " (statement)" for f in mt.COURIER_REQUIRED if not courier_map.get(f)]
    if missing:
        st.error("Please map these required columns: " + ", ".join(missing))
        st.stop()

    st.header("2. Rules")
    remit_days = st.slider("Days before 'unpaid' is flagged", 3, 21, 7)
    tol = st.number_input("Tolerance (Rs)", 0, 200, 10, help="Differences smaller than this are ignored.")

# first pass infers the rate card; the user may then edit it
as_of_arg = meta["as_of"] if meta else None
base_rate_json = json.dumps(meta["rate_card"]) if meta else ""
res0 = run_pipeline(orders_raw, courier_raw, json.dumps(order_map), json.dumps(courier_map),
                    base_rate_json, as_of_arg, remit_days, float(tol))

with st.sidebar:
    st.header("3. Courier rate card")
    st.caption("Fees from your courier contract. Charges above these are flagged. "
               + ("Loaded from the sample data." if meta else "Guessed from your data - please correct."))
    rc = res0["rate_card"]
    couriers = sorted(set(rc["delivery"]) | set(rc["return"]))
    rate_df = pd.DataFrame({"Courier": couriers,
                            "Delivery fee": [rc["delivery"].get(c, 0.0) for c in couriers],
                            "Return fee": [rc["return"].get(c, 0.0) for c in couriers]})
    edited = st.data_editor(rate_df, hide_index=True, disabled=["Courier"], key=f"rates_{source}")

rate_card = {"delivery": dict(zip(edited["Courier"], edited["Delivery fee"].astype(float))),
             "return": dict(zip(edited["Courier"], edited["Return fee"].astype(float)))}
res = run_pipeline(orders_raw, courier_raw, json.dumps(order_map), json.dumps(courier_map),
                   json.dumps(rate_card), as_of_arg, remit_days, float(tol))
data, head = res["data"], res["head"]

en = summary.english_summary(head, res["flag_table"], res["by_city"], res["by_category"])
ur = summary.urdu_summary(head, res["flag_table"], res["by_city"], res["by_category"])

tab_over, tab_rec, tab_profit, tab_risk, tab_val, tab_help = st.tabs(
    ["Overview", "Reconciliation", "Profit", "Return risk", "Validation", "Data quality & help"])

# ----------------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------------
with tab_over:
    total_at_risk = float(res["flag_table"]["Money at stake (Rs)"].sum())
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Orders", f"{head['orders']:,}")
    c2.metric("Return rate", f"{head['return_rate'] * 100:.1f}%", help="Returned / (delivered + returned)")
    c3.metric("Real profit", rs(head["profit"]), help="Cash received - product cost - fees - lost returns")
    c4.metric("Money problems", f"{int(res['flag_table']['Orders'].sum()):,} orders")
    c5.metric("Money at stake", rs(total_at_risk))

    left, right = st.columns([3, 2])
    with left:
        ft = res["flag_table"].sort_values("Money at stake (Rs)")
        fig = px.bar(ft, x="Money at stake (Rs)", y="What it means", orientation="h", text="Orders",
                     color_discrete_sequence=[WARN])
        fig.update_traces(texttemplate="%{text} orders", textposition="outside", cliponaxis=False)
        fig.update_layout(height=340, margin=dict(l=0, r=30, t=30, b=0), yaxis_title=None, title="Where your money is stuck")
        fig.update_xaxes(range=[0, max(float(ft["Money at stake (Rs)"].max()), 1) * 1.35])
        st.plotly_chart(fig, width="stretch")
    with right:
        status_counts = data["outcome"].value_counts().reset_index()
        status_counts.columns = ["Outcome", "Orders"]
        fig2 = px.pie(status_counts, names="Outcome", values="Orders", hole=0.55,
                      color="Outcome", color_discrete_map={"Delivered": GOOD, "Returned": WARN, "Pending": "#8b949e"})
        fig2.update_layout(height=340, margin=dict(l=0, r=0, t=30, b=0), title="Order outcomes")
        st.plotly_chart(fig2, width="stretch")

    lang = st.radio("Summary language", ["English", "اردو"], horizontal=True)
    if lang == "English":
        st.markdown(en)
    else:
        st.markdown(f'<div class="urdu">{md_to_html(ur)}</div>', unsafe_allow_html=True)

    st.download_button("⬇ Download full Excel report (with a claim sheet per courier)", to_excel(res, en),
                       "CODClear_report.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ----------------------------------------------------------------------------
# Reconciliation
# ----------------------------------------------------------------------------
with tab_rec:
    st.subheader("Orders where money or parcels do not add up")
    st.dataframe(res["flag_table"].style.format({"Money at stake (Rs)": "{:,.0f}"}), hide_index=True, width="stretch")
    pick = st.multiselect("Show issue types", fl.FLAG_ORDER, default=fl.FLAG_ORDER)
    courier_pick = st.multiselect("Courier", sorted(data["courier"].unique()), default=sorted(data["courier"].unique()))
    mask = data["is_flagged"] & data["courier"].isin(courier_pick)
    mask &= data[[f"flag_{p}" for p in pick]].any(axis=1) if pick else False
    show_cols = ["order_id", "order_date", "customer", "phone", "city", "courier", "tracking", "status",
                 "courier_status", "cod_amount", "courier_fee", "amount_remitted", "flags", "amount_at_risk"]
    show_cols = [c for c in show_cols if c in data.columns]
    view = data.loc[mask, show_cols].sort_values("amount_at_risk", ascending=False)
    st.caption(f"{len(view):,} orders, {rs(view['amount_at_risk'].sum())} at stake (largest first).")
    st.dataframe(view, hide_index=True, width="stretch", height=420)
    st.download_button("⬇ Download this list (CSV)", csv_bytes(view), "flagged_orders.csv", "text/csv")

# ----------------------------------------------------------------------------
# Profit
# ----------------------------------------------------------------------------
with tab_profit:
    st.subheader("Real profit (based on cash actually received)")
    st.caption("Delivered: money remitted − product cost. Returned: −courier fee, and −product cost if the parcel never came back. "
               "Pending orders are excluded.")
    dim = st.radio("Group by", ["category", "city", "courier"], horizontal=True,
                   format_func=lambda x: {"category": "Product category", "city": "City", "courier": "Courier"}[x])
    g = {"category": res["by_category"], "city": res["by_city"], "courier": res["by_courier"]}[dim]
    a, b = st.columns(2)
    with a:
        f1 = px.bar(g.sort_values("profit"), x="profit", y=dim, orientation="h", title="Profit (Rs)",
                    color="profit", color_continuous_scale=[WARN, "#d0d7de", GOOD], color_continuous_midpoint=0)
        f1.update_layout(height=400, coloraxis_showscale=False, margin=dict(l=0, r=0, t=40, b=0), yaxis_title=None)
        st.plotly_chart(f1, width="stretch")
    with b:
        f2 = px.bar(g.sort_values("return_rate_%"), x="return_rate_%", y=dim, orientation="h", title="Return rate (%)",
                    color_discrete_sequence=[ACCENT])
        f2.update_layout(height=400, margin=dict(l=0, r=0, t=40, b=0), yaxis_title=None)
        st.plotly_chart(f2, width="stretch")
    st.dataframe(g.style.format({"revenue": "{:,.0f}", "profit": "{:,.0f}", "profit_per_order": "{:,.0f}"}),
                 hide_index=True, width="stretch")
    loss = g[g["profit"] < 0]
    if len(loss):
        st.warning("Losing money on: " + ", ".join(str(x) for x in loss[dim]))

# ----------------------------------------------------------------------------
# Return risk
# ----------------------------------------------------------------------------
with tab_risk:
    st.subheader("Return-risk model")
    st.caption("Predicts which orders are likely to be returned, using only information known when the order is placed. "
               "Evaluated on a **later time period** than it was trained on, to avoid data leakage.")
    m = run_model(data)
    if not m["ok"]:
        st.warning(m["reason"])
    else:
        names = {"logistic": "Logistic regression", "boosting": "Gradient boosting"}
        st.success(f"Chosen model: **{names[m['chosen']]}** (selected on a validation slice of the training period, not on the test set). "
                   f"Trained on {m['train_rows']:,} orders up to {pd.Timestamp(m['cutoff']).date()}; tested on the {m['test_rows']:,} orders after it.")
        mt_ = m["metrics"].rename(index={"logistic": "Logistic regression", "boosting": "Gradient boosting"})
        mt_ = mt_.rename(columns={"roc_auc": "ROC AUC", "pr_auc": "PR AUC", "brier": "Brier (lower=better)",
                                  "brier_baseline": "Brier of baseline", "precision_top20": "Precision in top 20%",
                                  "recall_top20": "Recall in top 20%", "lift_top20": "Lift in top 20%"})
        st.dataframe(mt_.style.format("{:.3f}"), width="stretch")
        best = m["metrics"].loc[m["chosen"]]
        k1, k2, k3 = st.columns(3)
        k1.metric("ROC AUC (0.5 = guessing)", f"{best['roc_auc']:.2f}")
        k2.metric("Top-20% riskiest orders contain", f"{best['recall_top20'] * 100:.0f}% of returns")
        k3.metric("Hit rate in that group", f"{best['precision_top20'] * 100:.0f}%",
                  delta=f"{best['lift_top20']:.1f}x average", help="vs. the overall return rate on the test period")
        c_a, c_b = st.columns(2)
        with c_a:
            cal = m["calibration"]
            fc = px.line(cal, x="predicted", y="actual", markers=True, title="Calibration: predicted vs actual return rate")
            lim = max(cal["predicted"].max(), cal["actual"].max()) * 1.1
            fc.add_shape(type="line", x0=0, y0=0, x1=lim, y1=lim, line=dict(dash="dash", color="#8b949e"))
            fc.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fc, width="stretch")
        with c_b:
            imp = m["importance"].sort_values("importance")
            fi = px.bar(imp, x="importance", y="feature", orientation="h", title="What drives risk (permutation importance)",
                        color_discrete_sequence=[ACCENT])
            fi.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0), yaxis_title=None)
            st.plotly_chart(fi, width="stretch")

        st.markdown("#### Pending orders ranked by return risk")
        pend = m["pending"]
        if len(pend):
            band = st.multiselect("Risk band", ["High", "Medium", "Low"], default=["High", "Medium"])
            pv = pend[pend["risk_band"].isin(band)].sort_values("return_risk", ascending=False)
            pv = pv[["order_id", "customer", "phone", "city", "category", "courier", "cod_amount", "return_risk", "risk_band"]].copy()
            pv["return_risk"] = (pv["return_risk"] * 100).round(1)
            pv = pv.rename(columns={"return_risk": "return risk %"})
            st.dataframe(pv, hide_index=True, width="stretch", height=320)
            st.caption("Suggested action for High-risk orders: confirm by phone or WhatsApp before dispatch. "
                       f"High = risk at least 2x the average ({m['overall_rate'] * 100:.0f}%).")
            st.download_button("⬇ Download risk list (CSV)", csv_bytes(pv), "return_risk_pending.csv", "text/csv")
        else:
            st.info("No pending orders in this data.")

# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------
with tab_val:
    st.subheader("Does the tool actually catch the errors?")
    if truth is None:
        st.info("Validation needs known answers, so it only runs on the sample data, where errors were planted on purpose. "
                "Switch to *Sample data* in the sidebar.")
    else:
        v = fl.validate_against_truth(data, truth)
        st.dataframe(v.style.format({"Precision": "{:.2f}", "Recall": "{:.2f}", "F1": "{:.2f}"}), hide_index=True, width="stretch")
        tot_p, tot_f = int(v["Planted"].sum()), int(v["Found (true)"].sum())
        st.markdown(f"**{tot_f} of {tot_p}** planted errors found, with **{int(v['False alarms'].sum())}** false alarms.")
        st.warning("Be honest about what this shows: the planted errors are clean and unambiguous, so near-perfect scores are expected. "
                   "Real courier statements are messier. This proves the logic works as designed — it does not prove it will find every problem in real files.")
        merged_t = data.merge(truth[["Order ID", "true_return_prob"]], left_on="order_id", right_on="Order ID")
        res_t = merged_t[merged_t["outcome"] != "Pending"]
        if res_t["outcome"].nunique() == 2:
            from sklearn.metrics import roc_auc_score
            oracle = roc_auc_score(res_t["outcome"] == "Returned", res_t["true_return_prob"])
            st.markdown(f"**Return-risk ceiling:** even knowing the true return probabilities, ROC AUC would only be **{oracle:.2f}** "
                        "because returns are partly random. The trained model should be judged against that ceiling, not against 1.0.")

# ----------------------------------------------------------------------------
# Help
# ----------------------------------------------------------------------------
with tab_help:
    st.subheader("Data quality report")
    r = res["reports"]
    q1, q2, q3 = st.columns(3)
    q1.metric("Order rows read", f"{r['orders']['rows_in']:,}")
    q1.caption(f"{r['orders']['duplicates_removed']} duplicate orders removed · {r['orders']['rows_dropped_bad_values']} rows dropped (bad date/amount)")
    q2.metric("Courier rows read", f"{r['courier']['rows_in']:,}")
    q2.caption(f"{r['courier']['duplicates_removed']} duplicate tracking numbers removed")
    q3.metric("Orders matched", f"{r['match']['exact'] + r['match']['fuzzy']:,} of {r['match']['orders']:,}")
    q3.caption(f"{r['match']['exact']} exact · {r['match']['fuzzy']} fuzzy (typo-tolerant) · {r['match']['unmatched_orders']} not found in statement · "
               f"{r['match']['statement_rows_without_order']} statement rows with no order")

    st.markdown("#### Try it with a sample file format")
    cs1, cs2 = st.columns(2)
    sample_o, sample_c, _ = make_sample(500, 7)
    cs1.download_button("⬇ Sample order sheet (CSV)", csv_bytes(sample_o), "sample_orders.csv", "text/csv")
    cs2.download_button("⬇ Sample courier statement (CSV)", csv_bytes(sample_c), "sample_courier_statement.csv", "text/csv")

    st.markdown("#### Method")
    st.markdown(
        """
1. **Clean** — normalise phone numbers (+92 / 92 / 03xx), fix city spellings (fuzzy), standardise tracking numbers and statuses, remove duplicate orders.
2. **Match** — join orders to the courier statement by tracking number; leftovers get a typo-tolerant fuzzy match.
3. **Flag** — six rule-based checks (unpaid, short-paid, fee above rate card, return never received, missing from statement, status mismatch).
4. **Profit** — cash-based profit per order, grouped by category, city and courier.
5. **Predict** — return-risk model (logistic regression vs gradient boosting vs average-rate baseline) with a **time-based split**, a gap between train and test, and model selection on a validation slice. Customer history features only use orders already resolved at order time.
6. **Explain** — plain-language summary in English and Urdu, generated from templates (no external AI service, no data leaves your computer).

**Limitations:** rules assume one row per parcel in the courier statement; thresholds (7 days, Rs 10) are editable; the rate card must match your contract;
the model needs a few hundred finished orders; results on sample data come from a simulator and are not real-world performance.
        """
    )
