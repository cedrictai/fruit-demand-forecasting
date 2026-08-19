"""
Shared logic for the sales forecasting project.
Used by both forecast_pipeline.py (CLI/weekly run) and app.py (dashboard).
"""

import os
import re
import warnings
from datetime import timedelta
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
EXCEL_PATH = "durian_example.xlsx"
WAREHOUSE_PATH = "warehouse_example.xlsx"
LOG_PATH = "predictions_log.csv"
ALIAS_PATH = "product_aliases.csv"

COLUMN_MAP = {
    "銷售日期": "date",
    "店號": "shop_id",
    "店名": "shop_name",
    "貨號": "product_id",
    "貨品名稱": "product_name",
    "單位": "unit",
    "規格": "spec",
    "銷售量": "qty",
    "銷售金額": "revenue",
    "銷售成本": "cost",
}

WAREHOUSE_COLUMN_MAP = {
    "店號": "shop_id",
    "貨號": "product_id",
    "品名": "product_name",
    "收貨日期": "delivery_date",
    "落單日期": "order_date",
    "訂單數量": "qty_ordered",
    "收貨數量": "qty_received",
    "採購價": "purchase_price",
    "零售價": "retail_price",
    "訂單金額": "order_value",
}

TARGET_COL = "qty"
FEATURE_COLS = [
    "lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_mean_14",
    "day_of_week", "is_weekend", "shop_id_cat", "canonical_cat",
    "qty_received_3d", "qty_received_7d", "days_since_delivery",
]
# a shop+product combo must have sold within this many days of the most
# recent date in the whole file to be considered "still active" and get
# a next-day prediction. Stops the model from forecasting dead product codes.
ACTIVE_WINDOW_DAYS = 14


# ----------------------------------------------------------------------
# LOAD + CLEAN + DEDUPE
# ----------------------------------------------------------------------
def load_raw(path=EXCEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find {path}.")

    df = pd.read_excel(path)
    keep_cols = [c for c in df.columns if c in COLUMN_MAP]
    df = df[keep_cols].rename(columns=COLUMN_MAP)

    df["date"] = pd.to_datetime(df["date"])
    df["shop_id"] = df["shop_id"].astype(str)
    df["product_id"] = df["product_id"].astype(str)
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0)

    return df


def dedupe(df):
    """Remove exact duplicate rows (same value across every column).
    Reports conflicting rows (same date+shop+product but different qty)
    separately, since those need a human look rather than a silent drop."""
    n_before = len(df)
    df = df.drop_duplicates(keep="first")
    n_exact_dupes = n_before - len(df)

    # detect same date+shop+product with DIFFERING qty (not simple re-paste)
    key = ["date", "shop_id", "product_id"]
    conflict_check = df.groupby(key)["qty"].nunique()
    conflicts = conflict_check[conflict_check > 1]

    report = {
        "exact_duplicates_removed": n_exact_dupes,
        "conflicting_rows_flagged": len(conflicts),
        "conflicts": conflicts,
    }
    return df, report


# ----------------------------------------------------------------------
# PRODUCT ALIAS / CANONICAL KEY SYSTEM
# ----------------------------------------------------------------------
def _normalize_spec(spec, unit):
    """Turn '35LB' / '35磅' / '20KG(44磅)' / '磅' into a comparable bucket."""
    s = str(spec) if pd.notna(spec) else ""
    s = s.replace("磅", "LB").replace("個", "CT")
    s = re.sub(r"[()（）]", "", s)
    s = s.strip().upper()
    if not s or s == str(unit).upper():
        s = str(unit).upper() if pd.notna(unit) else "UNIT"
    return s


def _normalize_name(name):
    """Strip bracketed qualifiers like (果肉), (TP), (綠色膠帶) to get a base name."""
    s = str(name)
    s = re.sub(r"[\(（].*?[\)）]", "", s)  # remove (...)
    s = s.strip()
    return s if s else str(name).strip()


def build_alias_starter(df, path=ALIAS_PATH):
    """Generate a starter alias mapping file from the data, one row per
    product_id, with an auto-suggested canonical name. This file is meant
    to be reviewed/edited by the user -- especially for ambiguous cases."""
    info = df.groupby("product_id").agg(
        product_name=("product_name", "first"),
        unit=("unit", "first"),
        spec=("spec", "first"),
        min_date=("date", "min"),
        max_date=("date", "max"),
        rows=("date", "count"),
        avg_qty=("qty", "mean"),
    ).reset_index()

    info["suggested_canonical"] = info.apply(
        lambda r: f"{_normalize_name(r['product_name'])}_{_normalize_spec(r['spec'], r['unit'])}",
        axis=1,
    )
    info["is_active"] = info["max_date"] >= (df["date"].max() - pd.Timedelta(days=ACTIVE_WINDOW_DAYS))
    info["canonical_name"] = info["suggested_canonical"]  # user-editable column
    info["notes"] = ""

    info = info.sort_values(["is_active", "min_date"], ascending=[False, True])
    info.to_csv(path, index=False)
    return info


def load_aliases(path=ALIAS_PATH):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, dtype={"product_id": str})


def detect_new_codes(df, alias_df):
    """Find product_ids in df that aren't yet in the alias file, and
    suggest the closest existing canonical name by text similarity."""
    if alias_df is None:
        return pd.DataFrame()

    known_ids = set(alias_df["product_id"].astype(str))
    seen_ids = set(df["product_id"].astype(str))
    new_ids = seen_ids - known_ids

    if not new_ids:
        return pd.DataFrame()

    known_names = alias_df[["canonical_name"]].drop_duplicates()["canonical_name"].tolist()
    rows = []
    for pid in new_ids:
        sub = df[df["product_id"] == pid].iloc[0]
        candidate = f"{_normalize_name(sub['product_name'])}_{_normalize_spec(sub['spec'], sub['unit'])}"
        best_match, best_score = None, 0
        for kn in known_names:
            score = SequenceMatcher(None, candidate, kn).ratio()
            if score > best_score:
                best_match, best_score = kn, score
        rows.append({
            "product_id": pid,
            "product_name": sub["product_name"],
            "unit": sub["unit"],
            "spec": sub["spec"],
            "suggested_canonical": candidate,
            "closest_existing_match": best_match,
            "similarity": round(best_score, 2),
        })
    return pd.DataFrame(rows).sort_values("similarity", ascending=False)


def apply_aliases(df, alias_df):
    """Attach a canonical_name column. Falls back to product_id if a code
    isn't in the alias file yet (so the pipeline never crashes on new codes,
    it just treats them as their own product until you map them)."""
    if alias_df is None:
        df = df.copy()
        df["canonical_name"] = df["product_id"]
        return df

    lookup = alias_df.set_index("product_id")["canonical_name"].to_dict()
    df = df.copy()
    df["canonical_name"] = df["product_id"].map(lookup).fillna(df["product_id"])
    return df


# ----------------------------------------------------------------------
# WAREHOUSE / DELIVERY DATA
# ----------------------------------------------------------------------
def load_warehouse(path=WAREHOUSE_PATH):
    """Load the warehouse delivery/receiving log. Returns None if the file
    doesn't exist yet, so the pipeline works fine without it."""
    if not os.path.exists(path):
        return None

    df = pd.read_excel(path)
    keep_cols = [c for c in df.columns if c in WAREHOUSE_COLUMN_MAP]
    df = df[keep_cols].rename(columns=WAREHOUSE_COLUMN_MAP)

    df["delivery_date"] = pd.to_datetime(df["delivery_date"])
    df["shop_id"] = df["shop_id"].astype(str)
    df["product_id"] = df["product_id"].astype(str)
    df["qty_received"] = pd.to_numeric(df["qty_received"], errors="coerce").fillna(0)

    df = df.dropna(subset=["delivery_date"])
    return df


def build_delivery_features(feat_df, warehouse_df, alias_df):
    """Attach delivery-history features to the sales feature dataframe:
    how much stock arrived recently, and how long since the last delivery.
    This is what actually explains supply-push spikes (warehouse clearing
    stock), which sales history alone can't predict."""
    if warehouse_df is None or warehouse_df.empty:
        feat_df = feat_df.copy()
        for col in ["qty_received_today", "qty_received_3d", "qty_received_7d"]:
            feat_df[col] = 0
        feat_df["days_since_delivery"] = 999  # sentinel: no delivery data available
        return feat_df

    wh = apply_aliases(warehouse_df, alias_df)
    daily_deliveries = wh.groupby(["shop_id", "canonical_name", "delivery_date"], as_index=False)["qty_received"].sum()
    daily_deliveries = daily_deliveries.rename(columns={"delivery_date": "date"})

    feat_df = feat_df.copy()
    feat_df = feat_df.merge(daily_deliveries, on=["shop_id", "canonical_name", "date"], how="left")
    feat_df["qty_received"] = feat_df["qty_received"].fillna(0)
    feat_df = feat_df.rename(columns={"qty_received": "qty_received_today"})

    feat_df = feat_df.sort_values(["shop_id", "canonical_name", "date"])
    grp = feat_df.groupby(["shop_id", "canonical_name"])["qty_received_today"]
    feat_df["qty_received_3d"] = grp.transform(lambda s: s.rolling(3, min_periods=1).sum())
    feat_df["qty_received_7d"] = grp.transform(lambda s: s.rolling(7, min_periods=1).sum())

    def days_since_last(s):
        out, last_seen = [], None
        for i, v in enumerate(s):
            if v > 0:
                last_seen = i
            out.append(999 if last_seen is None else i - last_seen)
        return pd.Series(out, index=s.index)

    feat_df["days_since_delivery"] = feat_df.groupby(["shop_id", "canonical_name"])["qty_received_today"].transform(days_since_last)
    return feat_df


# ----------------------------------------------------------------------
# DATA COVERAGE / GAP REPORT
# ----------------------------------------------------------------------
def coverage_report(df):
    full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    active_dates = set(df["date"].dt.normalize().unique())
    missing_dates = [d for d in full_range if d not in active_dates]

    return {
        "min_date": df["date"].min(),
        "max_date": df["date"].max(),
        "n_days_span": len(full_range),
        "n_days_with_data": len(active_dates),
        "missing_dates": missing_dates,
        "n_shops": df["shop_id"].nunique(),
        "n_products": df["product_id"].nunique(),
        "n_rows": len(df),
    }


# ----------------------------------------------------------------------
# FEATURE ENGINEERING (now keyed on canonical_name, not product_id)
# ----------------------------------------------------------------------
def prep_full_pipeline(excel_path=EXCEL_PATH, alias_path=ALIAS_PATH, warehouse_path=WAREHOUSE_PATH):
    """One call that does: load -> dedupe -> alias mapping (+creates a
    starter alias file if missing) -> loads warehouse data if present ->
    returns (df, dedupe_report, new_codes_df, warehouse_df, alias_df)."""
    raw = load_raw(excel_path)
    df, dedupe_report = dedupe(raw)

    if not os.path.exists(alias_path):
        build_alias_starter(df, alias_path)

    alias_df = load_aliases(alias_path)
    new_codes = detect_new_codes(df, alias_df)

    df = apply_aliases(df, alias_df)
    warehouse_df = load_warehouse(warehouse_path)
    return df, dedupe_report, new_codes, warehouse_df, alias_df


def build_full_features(df, warehouse_df, alias_df):
    """Sales lag/rolling features + delivery features, combined."""
    feat_df = build_features(df)
    feat_df = build_delivery_features(feat_df, warehouse_df, alias_df)
    return feat_df


def build_features(df):
    df = df.copy()

    # aggregate multiple rows for the same shop+canonical_product+day
    # (e.g. two serials active same week) into one real total
    df = df.groupby(["shop_id", "shop_name", "canonical_name", "date"], as_index=False)["qty"].sum()

    filled_frames = []
    for (shop, prod), g in df.groupby(["shop_id", "canonical_name"]):
        g = g.set_index("date").sort_index()
        full_range = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full_range)
        g["shop_id"] = shop
        g["canonical_name"] = prod
        g["shop_name"] = g["shop_name"].ffill().bfill()
        g["qty"] = g["qty"].fillna(0)
        g.index.name = "date"
        filled_frames.append(g.reset_index())
    df = pd.concat(filled_frames, ignore_index=True)

    df = df.sort_values(["shop_id", "canonical_name", "date"]).reset_index(drop=True)

    df["lag_1"] = df.groupby(["shop_id", "canonical_name"])["qty"].shift(1)
    df["lag_7"] = df.groupby(["shop_id", "canonical_name"])["qty"].shift(7)
    df["lag_14"] = df.groupby(["shop_id", "canonical_name"])["qty"].shift(14)
    df["roll_mean_7"] = df.groupby(["shop_id", "canonical_name"])["qty"].transform(
        lambda s: s.shift(1).rolling(7).mean()
    )
    df["roll_mean_14"] = df.groupby(["shop_id", "canonical_name"])["qty"].transform(
        lambda s: s.shift(1).rolling(14).mean()
    )

    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["shop_id_cat"] = df["shop_id"].astype("category").cat.codes
    df["canonical_cat"] = df["canonical_name"].astype("category").cat.codes

    return df


# ----------------------------------------------------------------------
# TRAIN / PREDICT
# ----------------------------------------------------------------------
def train_model(df):
    train_df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])
    if len(train_df) < 30:
        raise ValueError(f"Not enough history to train yet ({len(train_df)} usable rows).")

    X, y = train_df[FEATURE_COLS], train_df[TARGET_COL]
    try:
        import lightgbm as lgb
        model = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            min_child_samples=10, random_state=42, verbose=-1,
        )
        model.fit(X, y)
    except ImportError:
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=300, random_state=42)
        model.fit(X, y)
    return model


def predict_next_day(df, model, active_window_days=ACTIVE_WINDOW_DAYS):
    global_max_date = df["date"].max()
    target_date = global_max_date + timedelta(days=1)

    # only forecast shop+product combos that actually sold recently --
    # otherwise we'd be "predicting tomorrow" for products that stopped
    # being sold months ago (e.g. a retired 貨號 from a past season).
    last_sale = df[df["qty"] > 0].groupby(["shop_id", "canonical_name"])["date"].max()
    active_keys = last_sale[last_sale >= global_max_date - timedelta(days=active_window_days)].index

    latest = df.sort_values("date").groupby(["shop_id", "canonical_name"]).tail(1).copy()
    latest = latest.set_index(["shop_id", "canonical_name"])
    latest = latest.loc[latest.index.intersection(active_keys)].reset_index()

    if latest.empty:
        return pd.DataFrame(columns=["shop_id", "shop_name", "canonical_name",
                                       "target_date", "predicted_qty", "run_date"])

    df_sorted = df.sort_values("date")
    lag_7_all = df_sorted.groupby(["shop_id", "canonical_name"])["qty"].shift(6)
    lag_14_all = df_sorted.groupby(["shop_id", "canonical_name"])["qty"].shift(13)
    roll_7_all = df_sorted.groupby(["shop_id", "canonical_name"])["qty"].transform(lambda s: s.rolling(7).mean())
    roll_14_all = df_sorted.groupby(["shop_id", "canonical_name"])["qty"].transform(lambda s: s.rolling(14).mean())

    latest["lag_1"] = latest["qty"]
    latest["lag_7"] = lag_7_all.reindex(latest.index)
    latest["lag_14"] = lag_14_all.reindex(latest.index)
    latest["roll_mean_7"] = roll_7_all.reindex(latest.index)
    latest["roll_mean_14"] = roll_14_all.reindex(latest.index)

    latest["date"] = target_date
    latest["day_of_week"] = target_date.dayofweek
    latest["is_weekend"] = int(target_date.dayofweek in [5, 6])

    latest = latest.dropna(subset=FEATURE_COLS)
    preds = model.predict(latest[FEATURE_COLS])
    latest["predicted_qty"] = np.round(preds, 1).clip(min=0)

    result = latest[["shop_id", "shop_name", "canonical_name", "date", "predicted_qty"]].rename(
        columns={"date": "target_date"}
    )
    result["run_date"] = pd.Timestamp.today().normalize()
    return result


# ----------------------------------------------------------------------
# MARKET OVERVIEW (aggregate trend across all shops, per product)
# ----------------------------------------------------------------------
def market_daily_totals(df):
    """Total qty and revenue per canonical product per day, summed across
    all shops -- the 'index level' view, like a stock market ticker."""
    daily = df.groupby(["canonical_name", "date"], as_index=False).agg(
        total_qty=("qty", "sum"),
        total_revenue=("revenue", "sum") if "revenue" in df.columns else ("qty", "sum"),
    )
    daily = daily.sort_values(["canonical_name", "date"])
    daily["ma_7"] = daily.groupby("canonical_name")["total_qty"].transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    return daily


def market_movers(df, active_window_days=ACTIVE_WINDOW_DAYS):
    """Per canonical product: latest 7-day avg vs. the 7 days before that,
    like a week-over-week % change ticker. Only currently-active products."""
    daily = df.groupby(["canonical_name", "date"], as_index=False)["qty"].sum()
    max_date = df["date"].max()

    out = []
    for name, g in daily.groupby("canonical_name"):
        g = g.set_index("date").sort_index()
        full_range = pd.date_range(g.index.min(), max_date, freq="D")
        g = g.reindex(full_range).fillna(0)

        last_sale_date = df[(df["canonical_name"] == name) & (df["qty"] > 0)]["date"].max()
        if pd.isna(last_sale_date) or last_sale_date < max_date - pd.Timedelta(days=active_window_days):
            continue  # skip dead/retired products

        today_val = g["qty"].iloc[-1]
        week_avg = g["qty"].tail(7).mean()
        prior_week_avg = g["qty"].iloc[-14:-7].mean() if len(g) >= 14 else None
        pct_change = (
            ((week_avg - prior_week_avg) / prior_week_avg * 100)
            if prior_week_avg and prior_week_avg > 0 else None
        )
        out.append({
            "canonical_name": name,
            "latest_day_qty": today_val,
            "last_7d_avg": round(week_avg, 1),
            "prior_7d_avg": round(prior_week_avg, 1) if prior_week_avg is not None else None,
            "pct_change_wow": round(pct_change, 1) if pct_change is not None else None,
        })
    return pd.DataFrame(out).sort_values("last_7d_avg", ascending=False)


# ----------------------------------------------------------------------
# SUPPLY & DEMAND ANALYSIS (price elasticity, sell-through rate)
# ----------------------------------------------------------------------
def weekly_supply_demand(df, warehouse_df, alias_df, canonical_name=None, lookback_days=120):
    """Weekly, market-wide (all shops combined) view of: how much was
    delivered, at what average retail price, and how much actually sold --
    the basis for a price/volume demand curve and a sell-through rate.
    If canonical_name is None, combines ALL products together (useful when
    variety doesn't matter much and price level is the real driver).

    Restricted to the most recent `lookback_days` by default: this data has
    a large historical gap where old product codes were retired and new
    ones started, and mixing eras produces nonsense sell-through numbers
    (deliveries logged under one code, sales under another). Recent data
    stays within one continuous product-code era."""
    if warehouse_df is None or warehouse_df.empty:
        return pd.DataFrame()

    if lookback_days is not None:
        cutoff = df["date"].max() - pd.Timedelta(days=lookback_days)
        df = df[df["date"] >= cutoff]

    wh = apply_aliases(warehouse_df, alias_df)
    if canonical_name is None:
        sales = df.copy()
        # restrict to only product codes that actually appear in the sales
        # file (durian codes here) -- warehouse.xlsx covers ALL fruit, so
        # without this filter we'd pull in unrelated products' deliveries.
        durian_codes = set(df["canonical_name"].unique())
        deliv = wh[(wh["qty_received"] > 0) & (wh["canonical_name"].isin(durian_codes))].copy()
    else:
        sales = df[df["canonical_name"] == canonical_name].copy()
        deliv = wh[(wh["canonical_name"] == canonical_name) & (wh["qty_received"] > 0)].copy()

    if sales.empty or deliv.empty:
        return pd.DataFrame()

    sales["week"] = sales["date"].dt.to_period("W").apply(lambda p: p.start_time)
    deliv["week"] = deliv["delivery_date"].dt.to_period("W").apply(lambda p: p.start_time)

    weekly_sold = sales.groupby("week", as_index=False)["qty"].sum().rename(columns={"qty": "qty_sold"})

    def agg(g):
        has_price = "retail_price" in g.columns and g["retail_price"].notna().any() and g["qty_received"].sum() > 0
        avg_price = np.average(g["retail_price"].fillna(0), weights=g["qty_received"]) if has_price else np.nan

        cost_rows = g[g["purchase_price"] > 0] if "purchase_price" in g.columns else pd.DataFrame()
        avg_cost = (
            np.average(cost_rows["purchase_price"], weights=cost_rows["qty_received"])
            if len(cost_rows) > 0 and cost_rows["qty_received"].sum() > 0 else np.nan
        )
        return pd.Series({
            "qty_received": g["qty_received"].sum(),
            "avg_retail_price": avg_price,
            "avg_purchase_price": avg_cost,
        })

    weekly_deliv = deliv.groupby("week").apply(agg).reset_index()
    weekly = weekly_deliv.merge(weekly_sold, on="week", how="inner").sort_values("week")
    weekly["sell_through"] = weekly["qty_sold"] / weekly["qty_received"].replace(0, np.nan)
    return weekly


def estimate_elasticity(weekly, x_col, y_col):
    """Rough log-log elasticity: % change in y per 1% change in x.
    Returns (slope, correlation) or (None, None) if not enough clean data."""
    valid = weekly.dropna(subset=[x_col, y_col])
    valid = valid[(valid[x_col] > 0) & (valid[y_col] > 0)]
    if len(valid) < 4:
        return None, None
    corr = valid[x_col].corr(valid[y_col])
    slope, _ = np.polyfit(np.log(valid[x_col]), np.log(valid[y_col]), 1)
    return round(slope, 2), round(corr, 3)


def price_quantity_scenarios(weekly, cost_price=None, n_points=7, custom_price=None):
    """Build a scenario table: at various retail prices, what does the
    measured elasticity say weekly demand, revenue, and profit would be.
    Grounded entirely in the price range actually observed in the data --
    scenarios outside that range are flagged as extrapolation, not measurement.

    cost_price: override for purchase cost; defaults to the weighted average
    observed in the data if not given.
    custom_price: optionally include one specific price point of interest
    (e.g. today's actual price) even if it doesn't land on the grid.
    """
    valid = weekly.dropna(subset=["avg_retail_price", "qty_sold"])
    valid = valid[(valid["avg_retail_price"] > 0) & (valid["qty_sold"] > 0)]
    if len(valid) < 4:
        return None, "Not enough clean price/sales data to build scenarios."

    slope, corr = estimate_elasticity(weekly, "avg_retail_price", "qty_sold")
    if slope is None:
        return None, "Could not estimate a price/demand relationship from this data."

    baseline_price = valid["avg_retail_price"].median()
    baseline_qty = valid["qty_sold"].median()
    observed_min = valid["avg_retail_price"].min()
    observed_max = valid["avg_retail_price"].max()
    avg_sell_through = weekly["sell_through"].mean() if "sell_through" in weekly.columns else np.nan

    if cost_price is None:
        cost_price = weekly["avg_purchase_price"].mean() if "avg_purchase_price" in weekly.columns else np.nan

    price_points = list(np.linspace(observed_min, observed_max, n_points))
    if custom_price is not None and custom_price not in price_points:
        price_points.append(custom_price)
    price_points = sorted(set(round(p, 1) for p in price_points))

    rows = []
    for price in price_points:
        est_qty = baseline_qty * (price / baseline_price) ** slope
        revenue = price * est_qty
        cost = cost_price * est_qty if pd.notna(cost_price) else np.nan
        profit = revenue - cost if pd.notna(cost) else np.nan
        recommended_order = est_qty / avg_sell_through if pd.notna(avg_sell_through) and avg_sell_through > 0 else np.nan
        in_range = (observed_min - 0.05) <= price <= (observed_max + 0.05)  # small tolerance for rounding

        rows.append({
            "retail_price": price,
            "in_observed_range": in_range,
            "est_weekly_qty_sold": round(est_qty, 0),
            "est_weekly_revenue": round(revenue, 0),
            "est_weekly_cost": round(cost, 0) if pd.notna(cost) else None,
            "est_weekly_profit": round(profit, 0) if pd.notna(profit) else None,
            "recommended_order_qty": round(recommended_order, 0) if pd.notna(recommended_order) else None,
        })

    result = pd.DataFrame(rows)
    meta = {
        "elasticity": slope, "correlation": corr,
        "baseline_price": round(baseline_price, 2), "baseline_qty": round(baseline_qty, 0),
        "observed_min_price": round(observed_min, 2), "observed_max_price": round(observed_max, 2),
        "avg_sell_through": round(avg_sell_through, 3) if pd.notna(avg_sell_through) else None,
        "cost_price_used": round(cost_price, 2) if pd.notna(cost_price) else None,
    }
    return result, meta


def evaluate_past_predictions(actuals_df, log_path=LOG_PATH):
    if not os.path.exists(log_path):
        return None, "No prediction log yet."

    log = pd.read_csv(log_path, parse_dates=["target_date", "run_date"])
    actuals = actuals_df.groupby(["shop_id", "canonical_name", "date"], as_index=False)["qty"].sum()
    actuals = actuals.rename(columns={"date": "target_date", "qty": "actual_qty"})

    log["shop_id"] = log["shop_id"].astype(str)
    actuals["shop_id"] = actuals["shop_id"].astype(str)

    merged = log.merge(actuals, on=["shop_id", "canonical_name", "target_date"], how="inner")

    if "scored" not in log.columns:
        log["scored"] = False
    merged = merged[~merged["target_date"].isin(log.loc[log["scored"] == True, "target_date"])]

    if merged.empty:
        return None, "No newly-available actuals to score yet."

    merged["abs_error"] = (merged["predicted_qty"] - merged["actual_qty"]).abs()
    merged["pct_error"] = np.where(
        merged["actual_qty"] > 0, merged["abs_error"] / merged["actual_qty"] * 100, np.nan
    )

    scored_dates = merged["target_date"].unique()
    log.loc[log["target_date"].isin(scored_dates), "scored"] = True
    log.to_csv(log_path, index=False)

    return merged, None


def append_to_log(new_predictions, log_path=LOG_PATH):
    new_predictions = new_predictions.copy()
    new_predictions["scored"] = False
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path, parse_dates=["target_date", "run_date"])
        combined = pd.concat([existing, new_predictions], ignore_index=True)
        combined = combined.drop_duplicates(subset=["shop_id", "canonical_name", "target_date"], keep="last")
    else:
        combined = new_predictions
    combined.to_csv(log_path, index=False)


def load_log(log_path=LOG_PATH):
    if not os.path.exists(log_path):
        return pd.DataFrame()
    df = pd.read_csv(log_path, parse_dates=["target_date", "run_date"])
    df["shop_id"] = df["shop_id"].astype(str)
    return df
