"""
Weekly Sales Forecasting Pipeline (CLI)
========================================
Run this each time you update test.xlsx:

    python forecast_pipeline.py

What it does:
  1. Loads + dedupes test.xlsx
  2. Applies your product_aliases.csv mapping (creates a starter one on
     first run -- open and review/edit it, especially canonical_name)
  3. Warns about any new 貨號 codes not yet in the alias file
  4. Reports the data's date coverage and any missing days
  5. Scores last run's predictions against newly-available actuals
  6. Trains on all history, predicts next day per shop+product
  7. Saves predictions to predictions_log.csv
"""

import common as c


def main():
    print(f"Loading {c.EXCEL_PATH} ...")
    df, dedupe_report, new_codes, warehouse_df, alias_df = c.prep_full_pipeline()

    if warehouse_df is not None:
        print(f"Loaded {c.WAREHOUSE_PATH}: {len(warehouse_df)} delivery records "
              f"({warehouse_df['delivery_date'].min().date()} to {warehouse_df['delivery_date'].max().date()})")
    else:
        print(f"No {c.WAREHOUSE_PATH} found -- predictions will not account for warehouse deliveries yet.")

    print(f"Removed {dedupe_report['exact_duplicates_removed']} exact duplicate rows.")
    if dedupe_report["conflicting_rows_flagged"] > 0:
        print(f"WARNING: {dedupe_report['conflicting_rows_flagged']} date+shop+product "
              f"combos have conflicting quantities (not simple duplicates) -- check these:")
        print(dedupe_report["conflicts"].head(10))

    if not new_codes.empty:
        print(f"\n*** {len(new_codes)} new product code(s) found that aren't in "
              f"{c.ALIAS_PATH} yet: ***")
        print(new_codes.to_string(index=False))
        print(f"They're being treated as standalone products for now. To merge them "
              f"with an existing product's history, edit {c.ALIAS_PATH} and set their "
              f"canonical_name to match.\n")

    cov = c.coverage_report(df)
    print(f"\nData covers {cov['min_date'].date()} to {cov['max_date'].date()} "
          f"({cov['n_days_with_data']}/{cov['n_days_span']} days have data, "
          f"{cov['n_shops']} shops, {cov['n_products']} product codes, {cov['n_rows']} rows)")
    if cov["missing_dates"]:
        gap_preview = ", ".join(d.strftime("%Y-%m-%d") for d in cov["missing_dates"][:5])
        more = f" (+{len(cov['missing_dates']) - 5} more)" if len(cov["missing_dates"]) > 5 else ""
        print(f"Missing days: {gap_preview}{more}")

    scored, msg = c.evaluate_past_predictions(df, c.LOG_PATH)
    if scored is not None:
        print("\n=== Accuracy check on past predictions ===")
        print(f"Rows evaluated: {len(scored)}")
        print(f"MAE (avg units off): {scored['abs_error'].mean():.2f}")
        print(f"Median % error: {scored['pct_error'].median():.1f}%")
        worst = scored.sort_values("abs_error", ascending=False).head(5)
        print("\nBiggest misses:")
        print(worst[["shop_id", "canonical_name", "target_date", "predicted_qty",
                      "actual_qty", "abs_error"]].to_string(index=False))
    else:
        print(f"\n{msg}")

    print("\nBuilding features...")
    feat_df = c.build_full_features(df, warehouse_df, alias_df)

    print("Training model...")
    model = c.train_model(feat_df)

    print("Predicting next day...")
    preds = c.predict_next_day(feat_df, model)

    print(f"\n=== Predictions for {preds['target_date'].iloc[0].date()} ===")
    print(preds[["shop_name", "canonical_name", "predicted_qty"]].to_string(index=False))

    c.append_to_log(preds, c.LOG_PATH)
    print(f"\nSaved predictions to {c.LOG_PATH}")


if __name__ == "__main__":
    main()
