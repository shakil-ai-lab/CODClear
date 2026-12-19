# CODClear — COD Reconciliation, Profit & Return-Risk Tool

**Course:** Tools and Techniques for Data Science — Term Project, Option 2 (AI-based Data Science Tool)

A Streamlit tool for small online sellers in Pakistan who ship cash-on-delivery orders and track them in spreadsheets.
Upload an **order sheet** and a **courier payment statement** and CODClear will:

1. **Clean and match** the two files (messy phone numbers, city spellings, tracking numbers, duplicate orders, typo-tolerant matching).
2. **Find missing money** with six rule-based checks: unpaid deliveries, short payments, fees above the rate card, returns that never came back, orders missing from the statement, and status mismatches.
3. **Show real profit** (based on cash actually received) by product category, city and courier.
4. **Predict return risk** for pending orders with a leakage-safe, time-based evaluation.
5. **Explain** the findings in plain English and **Urdu**, and export an Excel report with one claim sheet per courier.

## Run it

```bash
python -m venv venv
# Windows:  venv\Scripts\activate        Mac/Linux:  source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

It opens at http://localhost:8501. Choose **Sample data (demo)** to try it immediately, or **Upload my files**
(CSV or Excel; examples are in `sample_data/`). Check the *Column mapping* panel for your own files.

Run the tests (17 unit tests + 1 app test): `python -m pytest -q`

## Project structure

```
app.py                  Streamlit interface (6 tabs)
codclear/generator.py   Synthetic data with planted errors + ground truth
codclear/matching.py    Column auto-mapping, cleaning, exact + fuzzy matching
codclear/flags.py       Six reconciliation checks, validation vs ground truth
codclear/profit.py      Cash-based profit by category / city / courier
codclear/model.py       Return-risk model, time-based split, calibration, importance
codclear/summary.py     English and Urdu summaries (templates, no external AI)
tests/                  pytest suite
sample_data/            Example input files
```

## How it works (for your viva)

| Step | Technique |
|---|---|
| Cleaning | Regex normalisation, `difflib` fuzzy merge of city spellings (most frequent spelling wins), status normalisation, deduplication |
| Matching | Exact join on tracking number, then fuzzy fallback (similarity ≥ 0.9) on leftovers |
| Flags | Deterministic business rules against a courier rate card (editable in the sidebar) with a tolerance in Rs |
| Profit | Delivered: remitted − cost. Returned: −fee, and −cost if the parcel never came back |
| Model | Logistic regression vs gradient boosting vs average-rate baseline |
| Evaluation | **Time-based split** with a 10-day gap, model selected on a validation slice (not on the test set), metrics: ROC AUC, PR AUC, Brier, precision/recall/lift in the top 20%, calibration table, permutation importance |
| Leakage control | Customer-history features use only orders already resolved when the new order was placed |

## Results on the built-in sample data (5,000 orders, seed 42)

- **Flags:** all 300 planted errors were found (50 of each of 6 types), with 0 false alarms.
- **Return model:** ROC AUC ≈ 0.66 vs 0.50 for the baseline; the riskiest 20% of orders contain ~31% of returns (1.6x lift). The theoretical ceiling on this synthetic data is ≈ 0.73, because returns are partly random.

## Honest limitations (say these yourself before the examiner does)

- The sample data is **simulated**. Planted errors are clean and unambiguous, so perfect flag accuracy is expected; real courier statements are messier. The return model's numbers also describe the simulator, not real customers.
- **No real seller data or courier statement formats were used.** Column auto-mapping handles common names and formats, but each courier's real file may need manual mapping.
- The rate card is guessed from the data when you upload files; correct it from your contract.
- The Urdu summary uses fixed templates; it should be proofread by a native speaker before being given to real users.
- The return-risk model needs a few hundred finished orders and does not use text or product images.
- It does not claim to be a novel research method. Reconciliation tools and return-prediction models exist; the contribution is a combined, spreadsheet-friendly workflow with a documented, leakage-aware evaluation.

## Possible future work

Real courier-statement parsers (TCS, Leopards, PostEx, Trax), WhatsApp/Shopify/WooCommerce import, SHAP explanations, user-level login and saved history, and a pilot with real sellers.
