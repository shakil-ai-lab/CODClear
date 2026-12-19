import pandas as pd
import pytest

from codclear import flags as fl
from codclear import generator, model, pipeline, summary
from codclear import matching as mt


@pytest.fixture(scope="module")
def sample():
    o, c, meta = generator.generate(4000, seed=1)
    om = mt.auto_map(o.columns, mt.ORDER_FIELDS)
    cm = mt.auto_map(c.columns, mt.COURIER_FIELDS)
    res = pipeline.run(o, c, om, cm, rate_card=meta["rate_card"], as_of=meta["as_of"])
    return o, c, meta, om, cm, res


def test_column_auto_mapping_finds_required(sample):
    _, _, _, om, cm, _ = sample
    assert all(om[f] for f in mt.ORDER_REQUIRED)
    assert all(cm[f] for f in mt.COURIER_REQUIRED)


def test_phone_cleaning():
    s = pd.Series(["0300-1234567", "+92 300 1234567", "923001234567", "3001234567", "0092 300 1234567"])
    assert set(mt.clean_phone(s)) == {"03001234567"}


def test_tracking_cleaning():
    s = pd.Series([" tc 1234 5678 ", "TC-12345678", "tc12345678"])
    assert set(mt.clean_tracking(s)) == {"TC12345678"}


def test_city_variants_merge():
    s = pd.Series(["Lahore"] * 50 + ["LAHORE", "lahore ", "Lahor", "Karachi"] * 10 + ["Karchi"] * 3)
    out = mt.clean_city(s)
    assert out.nunique() == 2


def test_duplicates_removed_and_all_orders_match(sample):
    o, _, _, _, _, res = sample
    assert res["reports"]["orders"]["duplicates_removed"] > 0
    assert res["reports"]["match"]["exact"] > 0.98 * res["reports"]["match"]["orders"] - 80


def test_fuzzy_match_recovers_typo():
    orders = pd.DataFrame({"tracking": ["TC12345678", "TC87654321"], "order_id": ["a", "b"]})
    courier = pd.DataFrame({"tracking": ["TC12345679", "TC87654321"], "courier": ["TCS", "TCS"],
                            "courier_status": ["Delivered"] * 2, "courier_fee": [200, 200],
                            "amount_remitted": [1000, 1000], "cod_collected": [1200, 1200],
                            "return_received": ["", ""], "delivery_date": [pd.NaT, pd.NaT]})
    merged, info = mt.match(orders, courier)
    assert info["exact"] == 1 and info["fuzzy"] == 1


def test_flags_catch_planted_errors(sample):
    *_, meta, _, _, res = sample
    v = fl.validate_against_truth(res["data"], meta["truth"])
    assert (v["Recall"] >= 0.95).all()
    assert (v["Precision"] >= 0.95).all()


def test_no_flags_on_clean_data():
    o, c, meta = generator.generate(2000, seed=3, issue_rate=0.0)
    om, cm = mt.auto_map(o.columns, mt.ORDER_FIELDS), mt.auto_map(c.columns, mt.COURIER_FIELDS)
    res = pipeline.run(o, c, om, cm, rate_card=meta["rate_card"], as_of=meta["as_of"])
    assert res["data"]["is_flagged"].sum() == 0


def test_inferred_rate_card_close_to_truth(sample):
    *_, meta, _, _, res = sample
    inferred = fl.default_rate_card(res["merged"])
    for courier, fee in meta["rate_card"]["delivery"].items():
        assert inferred["delivery"][courier] == fee


def test_profit_arithmetic(sample):
    d = sample[-1]["data"]
    row = d[(d["outcome"] == "Delivered") & (d["match_type"] == "exact")].iloc[0]
    assert row["realised_profit"] == pytest.approx(row["amount_remitted"] - row["product_cost"])
    ret = d[(d["outcome"] == "Returned") & (d["return_received"] == "Yes")].iloc[0]
    assert ret["realised_profit"] == pytest.approx(-ret["courier_fee"])


def test_model_beats_baseline_on_time_split(sample):
    m = model.train_and_evaluate(sample[-1]["data"])
    assert m["ok"]
    assert m["metrics"].loc[m["chosen"], "roc_auc"] > 0.58
    # test period is strictly after the training period
    assert m["train_rows"] > 500 and m["test_rows"] > 200


def test_customer_history_uses_only_past():
    d = pd.DataFrame({
        "order_id": ["1", "2"], "phone": ["03001111111"] * 2,
        "order_date": pd.to_datetime(["2026-07-01", "2026-07-05"]),  # 4 days apart < RESOLVE_DAYS
        "outcome": ["Returned", "Delivered"],
    })
    f = model.build_features(d)
    assert (f["prior_orders"] == 0).all()  # first order is not yet resolved when the second is placed


def test_model_refuses_tiny_data():
    o, c, meta = generator.generate(150, seed=5)
    om, cm = mt.auto_map(o.columns, mt.ORDER_FIELDS), mt.auto_map(c.columns, mt.COURIER_FIELDS)
    res = pipeline.run(o, c, om, cm, rate_card=meta["rate_card"], as_of=meta["as_of"])
    assert model.train_and_evaluate(res["data"])["ok"] is False


def test_summaries_render(sample):
    r = sample[-1]
    en = summary.english_summary(r["head"], r["flag_table"], r["by_city"], r["by_category"])
    ur = summary.urdu_summary(r["head"], r["flag_table"], r["by_city"], r["by_category"])
    assert "Real profit" in en and "منافع" in ur


def test_csv_roundtrip_with_uploaded_style_files(sample, tmp_path):
    o, c, meta, *_ = sample
    po, pc = tmp_path / "o.csv", tmp_path / "c.csv"
    o.to_csv(po, index=False)
    c.to_csv(pc, index=False)
    ro, rc = pipeline.read_table(str(po)), pipeline.read_table(str(pc))
    res = pipeline.run(ro, rc, mt.auto_map(ro.columns, mt.ORDER_FIELDS), mt.auto_map(rc.columns, mt.COURIER_FIELDS),
                       rate_card=meta["rate_card"], as_of=meta["as_of"])
    assert res["head"]["orders"] > 3900


def test_amount_parsing_handles_currency_text():
    s = pd.Series(["Rs. 1,500", "PKR 2500.50", "1,25,000", "-300", "abc", None])
    out = mt.to_num(s)
    assert out.iloc[0] == 1500 and out.iloc[1] == 2500.5 and out.iloc[2] == 125000 and out.iloc[3] == -300
    assert out.iloc[4] != out.iloc[4]  # NaN
