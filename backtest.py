"""
Backtest: compare prediction accuracy WITH vs WITHOUT warehouse delivery
features, using real walk-forward validation (train on the past, predict
a day that already happened, compare to what actually occurred).
"""
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import common as c

df, dedupe_report, new_codes, warehouse_df, alias_df = c.prep_full_pipeline()

all_dates = sorted(df["date"].unique())
test_dates = all_dates[-14:]  # last 14 days as the test window
print(f"Backtesting on {len(test_dates)} days: {pd.Timestamp(test_dates[0]).date()} to {pd.Timestamp(test_dates[-1]).date()}")

def run_backtest(use_warehouse):
    results = []
    for i, test_date in enumerate(test_dates):
        train_df = df[df["date"] < test_date]
        if train_df.empty:
            continue
        feat_train = c.build_features(train_df)
        wh_for_features = warehouse_df if use_warehouse else None
        feat_train = c.build_delivery_features(feat_train, wh_for_features, alias_df)

        try:
            model = c.train_model(feat_train)
        except ValueError:
            continue

        preds = c.predict_next_day(feat_train, model)
        if preds.empty:
            continue

        actual = df[df["date"] == test_date].groupby(["shop_id", "canonical_name"], as_index=False)["qty"].sum()
        actual["shop_id"] = actual["shop_id"].astype(str)
        preds["shop_id"] = preds["shop_id"].astype(str)

        merged = preds.merge(actual, on=["shop_id", "canonical_name"], how="inner")
        merged["abs_error"] = (merged["predicted_qty"] - merged["qty"]).abs()
        merged["pct_error"] = np.where(merged["qty"] > 0, merged["abs_error"] / merged["qty"] * 100, np.nan)
        results.append(merged)
        print(f"  [{'with WH' if use_warehouse else 'no WH '}] {pd.Timestamp(test_date).date()}: "
              f"{len(merged)} preds scored, MAE={merged['abs_error'].mean():.2f}")

    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()

print("\n=== WITHOUT warehouse delivery features (baseline) ===")
baseline = run_backtest(use_warehouse=False)

print("\n=== WITH warehouse delivery features ===")
with_wh = run_backtest(use_warehouse=True)

print("\n\n================ SUMMARY ================")
for name, res in [("Baseline (no warehouse)", baseline), ("With warehouse features", with_wh)]:
    if res.empty:
        print(f"{name}: no results")
        continue
    print(f"{name}:")
    print(f"  Predictions scored: {len(res)}")
    print(f"  MAE: {res['abs_error'].mean():.2f}")
    print(f"  Median % error: {res['pct_error'].median():.1f}%")
    print(f"  RMSE: {np.sqrt((res['abs_error']**2).mean()):.2f}")
    print()
