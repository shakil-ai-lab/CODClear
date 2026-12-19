"""Plain-language summaries in English and Urdu (template-based, no external API)."""
from __future__ import annotations

import pandas as pd


def _rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def _facts(head: dict, flag_table: pd.DataFrame, by_city: pd.DataFrame, by_cat: pd.DataFrame) -> dict:
    ft = flag_table.set_index("Issue")
    f = {k: (int(ft.loc[k, "Orders"]), float(ft.loc[k, "Money at stake (Rs)"])) for k in ft.index}
    f["total_issues"] = int(sum(v[0] for v in f.values()))
    f["total_money"] = float(sum(v[1] for v in f.values() if isinstance(v, tuple)))
    worst_city = best_cat = None
    if len(by_city):
        c = by_city[by_city["orders"] >= 20]
        if len(c):
            r = c.sort_values("return_rate_%", ascending=False).iloc[0]
            worst_city = (r.iloc[0], float(r["return_rate_%"]))
    if len(by_cat):
        best_cat = by_cat.sort_values("profit", ascending=False).iloc[0].iloc[0]
    f["worst_city"], f["best_cat"] = worst_city, best_cat
    return f


def english_summary(head: dict, flag_table: pd.DataFrame, by_city: pd.DataFrame, by_cat: pd.DataFrame) -> str:
    f = _facts(head, flag_table, by_city, by_cat)
    lines = [
        f"**Orders:** {head['orders']:,} total — {head['delivered']:,} delivered, {head['returned']:,} returned, "
        f"{head['pending']:,} still pending. Return rate on finished orders: {head['return_rate'] * 100:.1f}%.",
        f"**Real profit so far:** {_rs(head['profit'])} (money actually received minus your product cost, after courier fees and lost returns).",
        f"**Money problems found:** {f['total_issues']:,} orders with an issue, about {_rs(f['total_money'])} at stake.",
    ]
    names = [("UNPAID", "delivered but not paid"), ("SHORT_PAID", "paid less than owed"),
             ("FEE_OVERCHARGE", "charged above your rate card"), ("RETURN_NOT_RECEIVED", "returns that never came back (cost of goods)"),
             ("MISSING_FROM_COURIER", "missing from the courier statement"), ("STATUS_MISMATCH", "status disagrees with courier")]
    for key, text in names:
        n, amt = f[key]
        if n:
            lines.append(f"- {n:,} orders {text}: {_rs(amt)}")
    if f["worst_city"]:
        lines.append(f"**Highest return rate:** {f['worst_city'][0]} ({f['worst_city'][1]:.0f}%).")
    if f["best_cat"]:
        lines.append(f"**Most profitable category:** {f['best_cat']}.")
    if f["UNPAID"][0] or f["SHORT_PAID"][0]:
        lines.append("**Next step:** send the unpaid and short-paid lists to your courier account manager and ask for settlement.")
    return "\n\n".join(lines)


def urdu_summary(head: dict, flag_table: pd.DataFrame, by_city: pd.DataFrame, by_cat: pd.DataFrame) -> str:
    f = _facts(head, flag_table, by_city, by_cat)
    lines = [
        f"**آرڈرز:** کل {head['orders']:,}، ڈیلیور شدہ {head['delivered']:,}، واپس آنے والے {head['returned']:,}، "
        f"اور {head['pending']:,} ابھی زیرِ عمل ہیں۔ مکمل آرڈرز پر واپسی کی شرح {head['return_rate'] * 100:.1f}٪ ہے۔",
        f"**اصل منافع اب تک:** {_rs(head['profit'])} (جو رقم واقعی ملی، اس میں سے مال کی لاگت، کورئیر فیس اور ضائع شدہ واپسیاں منفی کرنے کے بعد)۔",
        f"**رقم کے مسائل:** {f['total_issues']:,} آرڈرز میں مسئلہ ملا، تقریباً {_rs(f['total_money'])} داؤ پر ہیں۔",
    ]
    names = [("UNPAID", "ڈیلیور ہوئے مگر ادائیگی نہیں ملی"), ("SHORT_PAID", "کم رقم ادا کی گئی"),
             ("FEE_OVERCHARGE", "طے شدہ ریٹ سے زیادہ فیس کاٹی گئی"), ("RETURN_NOT_RECEIVED", "واپسی کا مال واپس نہیں پہنچا (مال کی لاگت)"),
             ("MISSING_FROM_COURIER", "کورئیر کی فائل میں موجود ہی نہیں"), ("STATUS_MISMATCH", "آپ کے اور کورئیر کے اسٹیٹس میں فرق ہے")]
    for key, text in names:
        n, amt = f[key]
        if n:
            lines.append(f"- {n:,} آرڈرز: {text} — {_rs(amt)}")
    if f["worst_city"]:
        lines.append(f"**سب سے زیادہ واپسی والا شہر:** {f['worst_city'][0]} ({f['worst_city'][1]:.0f}٪)۔")
    if f["best_cat"]:
        lines.append(f"**سب سے زیادہ منافع والی کیٹیگری:** {f['best_cat']}۔")
    if f["UNPAID"][0] or f["SHORT_PAID"][0]:
        lines.append("**اگلا قدم:** ادائیگی نہ ہونے اور کم ادائیگی والے آرڈرز کی فہرست اپنے کورئیر اکاؤنٹ مینیجر کو بھیجیں اور رقم کا تصفیہ مانگیں۔")
    return "\n\n".join(lines)
