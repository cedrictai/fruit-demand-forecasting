# Fruit Demand Forecasting Pipeline

A Python pipeline built during a retail purchasing internship to predict daily
sales demand per shop/product, using point-of-sale and warehouse delivery
data. All data in this repo is **synthetic** — generated to match the real
schema, no real company data included.

## What it does

- Trains a LightGBM model on historical sales (lag/rolling features + recent
  warehouse delivery volume) to predict next-day demand per shop and product
- Interactive Streamlit dashboard: market-wide trend view, per-shop drill-down,
  price/volume ("supply & demand") analysis, and a purchase/pricing scenario
  calculator
- Weekly-updatable: designed to be rerun as new sales/delivery data arrives,
  with a persistent accuracy log comparing past predictions to actuals

## Quick start

```
pip install pandas openpyxl lightgbm scikit-learn streamlit plotly
python forecast_pipeline.py          # CLI report
python -m streamlit run app.py       # interactive dashboard
```

## The non-obvious problems this had to solve

A demand-forecasting script is a fairly standard exercise once the input is
clean. What made this project non-trivial was the real-world mess underneath
the numbers — each of these was a real bug, caught and fixed, not a
hypothetical:

**1. Duplicate rows silently inflating totals.** The sales data contained
rows that had been logged more than once. Naive `.sum()` calls were quietly
overcounting real sales by a large margin before this was caught and a dedup
step was added.

**2. Product serial numbers rotate.** The company reissues a new internal
product code every time a batch changes, even for the exact same product.
A naive model would see each new code as a brand-new product with zero
history — destroying the lag/rolling features a forecasting model depends on
right when a rotation happens. Fixed with a canonical-name alias system:
new codes are auto-flagged with a suggested match to existing products,
confirmed by a human once, then merged for good.

**3. Predicting for dead products.** Early versions generated "next-day"
forecasts for product codes that had stopped selling months earlier, because
the model didn't check recency before forecasting. Fixed with an active-window
filter — only forecast for shop/product combinations with a recent real sale.

**4. Forgetting to filter a shared data source.** The warehouse delivery log
covers the whole company's fruit catalog, by design. An early version of the
combined-product analysis forgot to apply the obvious filter, pulling in
unrelated fruits' delivery records. The mistake surfaced through a sanity
check: sell-through rates came out over 400%, which isn't possible, and
traced back to the missing filter. Fixed by explicitly scoping warehouse
records to only the product codes present in the sales file being analyzed.

**5. Trusting a model without evidence.** Rather than assume adding warehouse
delivery data would improve predictions, a proper walk-forward backtest was
run — train on the past, predict a day that already happened, compare to what
actually occurred — with and without the delivery features. Result: a
measured ~12% reduction in mean absolute error from including delivery data,
consistent across 13 of 14 test days. Not assumed. Tested.

**6. Elasticity estimates only trustworthy within the price range actually
observed.** The price/demand and purchase-quantity calculator explicitly
flags when a requested price point falls outside the range the data has
actually seen, rather than silently extrapolating a number that looks
precise but isn't grounded in real evidence.

## Stack

`pandas` · `lightgbm` (falls back to `scikit-learn` RandomForest if
unavailable) · `streamlit` + `plotly` for the dashboard

## Files

| File | Purpose |
|---|---|
| `common.py` | Shared data loading, feature engineering, model training/prediction |
| `forecast_pipeline.py` | CLI entry point — run this to get a weekly report |
| `app.py` | Interactive Streamlit dashboard |
| `backtest.py` | Walk-forward validation comparing model variants |
| `durian_example.xlsx` | Synthetic sales data matching the real schema |
| `warehouse_example.xlsx` | Synthetic warehouse delivery data matching the real schema |
