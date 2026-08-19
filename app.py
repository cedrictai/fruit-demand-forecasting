"""
Sales Forecast Dashboard
=========================
Run with:
    streamlit run app.py

Lets you:
  - See what date range your data covers, and any gaps
  - Get warned about new product codes that need mapping
  - Pick a shop + product and see historical sales, next-day prediction,
    and how accurate past predictions have been
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

import common as c

st.set_page_config(page_title="Sales Forecast Dashboard", layout="wide")


@st.cache_data(ttl=300)
def load_everything():
    df, dedupe_report, new_codes, warehouse_df, alias_df = c.prep_full_pipeline()
    cov = c.coverage_report(df)
    feat_df = c.build_full_features(df, warehouse_df, alias_df)
    return df, dedupe_report, new_codes, cov, feat_df, warehouse_df, alias_df


@st.cache_resource(ttl=300)
def get_model(_feat_df_hash):
    # cache_resource keyed by a hash so retraining only happens when data changes
    df, _, _, _, feat_df, _, _ = load_everything()
    model = c.train_model(feat_df)
    preds = c.predict_next_day(feat_df, model)
    c.append_to_log(preds, c.LOG_PATH)
    return model, preds


st.title("🥭 Sales Forecast Dashboard")

with st.spinner("Loading data..."):
    df, dedupe_report, new_codes, cov, feat_df, warehouse_df, alias_df = load_everything()

# ---------------------------------------------------------------
# TOP: data health summary
# ---------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Data covers", f"{cov['min_date'].date()} → {cov['max_date'].date()}")
col2.metric("Days with data", f"{cov['n_days_with_data']} / {cov['n_days_span']}")
col3.metric("Shops", cov["n_shops"])
col4.metric("Product codes", cov["n_products"])

if dedupe_report["exact_duplicates_removed"] > 0:
    st.info(f"Removed {dedupe_report['exact_duplicates_removed']} exact duplicate rows automatically.")

if warehouse_df is not None:
    st.info(f"📦 Warehouse deliveries loaded: {len(warehouse_df)} records, "
            f"{warehouse_df['delivery_date'].min().date()} to {warehouse_df['delivery_date'].max().date()}. "
            f"Predictions factor in recent delivery volume.")
else:
    st.warning(f"No `{c.WAREHOUSE_PATH}` found — predictions aren't yet accounting for warehouse "
               f"delivery spikes. Add the file to the same folder to enable this.")

if dedupe_report["conflicting_rows_flagged"] > 0:
    with st.expander(f"⚠️ {dedupe_report['conflicting_rows_flagged']} rows have conflicting values (same date+shop+product, different qty) — worth checking the source file"):
        st.dataframe(dedupe_report["conflicts"])

if cov["missing_dates"]:
    with st.expander(f"📅 {len(cov['missing_dates'])} missing day(s) in the data range"):
        st.write(", ".join(d.strftime("%Y-%m-%d") for d in cov["missing_dates"]))

if not new_codes.empty:
    with st.expander(f"🆕 {len(new_codes)} new product code(s) not yet in product_aliases.csv", expanded=True):
        st.write("These are being treated as standalone products until you map them. "
                 "Edit `product_aliases.csv` and set `canonical_name` to merge with an existing product.")
        st.dataframe(new_codes)

st.divider()

# ---------------------------------------------------------------
# MARKET OVERVIEW -- stock-market-style ticker view across all shops
# ---------------------------------------------------------------
st.header("📈 Market Overview — all shops combined")
st.caption("Total sales across every shop, per product. Like a ticker for each durian SKU.")

market_daily = c.market_daily_totals(df)
movers = c.market_movers(df)

value_mode = st.radio("Show", ["Quantity", "Revenue"], horizontal=True)
value_col = "total_qty" if value_mode == "Quantity" else "total_revenue"

if not movers.empty:
    st.subheader("This week vs last week")
    n_tickers = len(movers)
    cols = st.columns(min(n_tickers, 6))
    for i, row in enumerate(movers.itertuples()):
        with cols[i % len(cols)]:
            delta = f"{row.pct_change_wow:+.1f}%" if row.pct_change_wow is not None else None
            st.metric(row.canonical_name, f"{row.last_7d_avg:.0f}/day avg", delta=delta)

st.subheader("Trend lines")
all_products = sorted(market_daily["canonical_name"].unique())
default_selection = movers["canonical_name"].head(6).tolist() if not movers.empty else all_products[:6]
selected_products = st.multiselect("Products to show", all_products, default=default_selection)
show_ma = st.checkbox("Smooth with 7-day moving average", value=True)

if selected_products:
    fig_market = go.Figure()
    for name in selected_products:
        sub = market_daily[market_daily["canonical_name"] == name]
        y = sub[value_col].rolling(7, min_periods=1).mean() if show_ma else sub[value_col]
        trace_name = f"{name} (7d avg)" if show_ma else name
        fig_market.add_trace(go.Scatter(
            x=sub["date"], y=y, mode="lines", name=trace_name,
            hovertemplate=f"%{{x}}<br>{trace_name}: %{{y:,.1f}}<extra></extra>",
        ))
    fig_market.update_layout(
        height=450, margin=dict(t=20, b=20),
        xaxis_title="Date", yaxis_title=f"{value_mode}" + (" (7-day avg)" if show_ma else " (raw daily total)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_market, width='stretch')
else:
    st.caption("Pick at least one product above to see its trend line.")

st.divider()

# ---------------------------------------------------------------
# SUPPLY & DEMAND -- price elasticity and sell-through rate
# ---------------------------------------------------------------
st.header("⚖️ Supply & Demand")
st.caption("How retail price relates to how much sells, and how much of what's delivered actually sells through — built from your warehouse delivery log.")

if warehouse_df is None:
    st.warning(f"No `{c.WAREHOUSE_PATH}` found — this section needs delivery/price data to work.")
else:
    sd_view = st.radio(
        "View", ["Combined (all durian types)", "Individual product"],
        horizontal=True, key="supply_demand_view",
        help="Combined treats all durian varieties as one market — useful if type matters less than price level (cheap vs. premium).",
    )

    if sd_view == "Combined (all durian types)":
        sd_label = "all durian combined"
        weekly_sd = c.weekly_supply_demand(df, warehouse_df, alias_df, canonical_name=None)
    else:
        sd_product = st.selectbox("Product", all_products, key="supply_demand_product")
        sd_label = sd_product
        weekly_sd = c.weekly_supply_demand(df, warehouse_df, alias_df, canonical_name=sd_product)

    st.caption("Restricted to the last ~120 days to avoid mixing across the product-code rotation gap in your data.")

    if weekly_sd.empty or len(weekly_sd) < 4:
        st.caption("Not enough overlapping weekly delivery + sales data yet for this view.")
    else:
        price_slope, price_corr = c.estimate_elasticity(weekly_sd, "avg_retail_price", "qty_sold")
        supply_slope, supply_corr = c.estimate_elasticity(weekly_sd, "qty_received", "qty_sold")

        colP, colS = st.columns(2)

        with colP:
            st.subheader("Price → Sales (demand curve)")
            if price_slope is not None:
                direction = "more" if price_slope < 0 else "less"
                st.metric("Price elasticity (rough)", f"{price_slope}",
                          help="Roughly: % change in qty sold per 1% change in price. Negative means lower price -> more sold.")
                st.caption(f"A 1% price drop is associated with about {abs(price_slope)}% {direction} sold "
                           f"(correlation: {price_corr}).")
                fig_price = go.Figure()
                fig_price.add_trace(go.Scatter(
                    x=weekly_sd["avg_retail_price"], y=weekly_sd["qty_sold"],
                    mode="markers+text", text=weekly_sd["week"].dt.strftime("%b %d"),
                    textposition="top center", marker=dict(size=10),
                ))
                fig_price.update_layout(height=350, margin=dict(t=20, b=20),
                                          xaxis_title="Avg retail price that week",
                                          yaxis_title="Qty sold that week")
                st.plotly_chart(fig_price, width='stretch')
            else:
                st.caption("Not enough price variation to estimate this yet.")

        with colS:
            st.subheader("Delivery volume → Sales (sell-through)")
            if supply_slope is not None:
                avg_sell_through = weekly_sd["sell_through"].mean()
                st.metric("Avg sell-through rate", f"{avg_sell_through:.0%}",
                          help="Share of delivered stock that actually sold that week.")
                st.caption(f"Delivery volume vs sales correlation: {supply_corr} "
                           f"(closer to 1.0 = sell-through rate stays steady regardless of delivery size; "
                           f"if this drops for very large deliveries, that's a sign of oversupply).")
                fig_supply = go.Figure()
                fig_supply.add_trace(go.Scatter(
                    x=weekly_sd["qty_received"], y=weekly_sd["qty_sold"],
                    mode="markers+text", text=weekly_sd["week"].dt.strftime("%b %d"),
                    textposition="top center", marker=dict(size=10, color="orange"),
                ))
                max_val = max(weekly_sd["qty_received"].max(), weekly_sd["qty_sold"].max())
                fig_supply.add_trace(go.Scatter(
                    x=[0, max_val], y=[0, max_val], mode="lines",
                    line=dict(dash="dash", color="gray"), name="100% sell-through line",
                ))
                fig_supply.update_layout(height=350, margin=dict(t=20, b=20),
                                           xaxis_title="Qty delivered that week",
                                           yaxis_title="Qty sold that week", showlegend=False)
                st.plotly_chart(fig_supply, width='stretch')
            else:
                st.caption("Not enough delivery volume variation to estimate this yet.")

        st.subheader("Sell-through rate over time")
        fig_st = go.Figure()
        fig_st.add_trace(go.Scatter(x=weekly_sd["week"], y=weekly_sd["sell_through"], mode="lines+markers"))
        fig_st.update_layout(height=250, margin=dict(t=20, b=20), yaxis_tickformat=".0%",
                               xaxis_title="Week", yaxis_title="Sell-through rate")
        st.plotly_chart(fig_st, width='stretch')

        # -----------------------------------------------------------
        # Purchase / pricing scenario calculator
        # -----------------------------------------------------------
        st.subheader("💰 Purchase & pricing calculator")
        st.caption("Estimates weekly demand, revenue, profit, and recommended order quantity at different retail prices — grounded in prices actually observed in your data.")

        scenarios, meta = c.price_quantity_scenarios(weekly_sd)
        if scenarios is None:
            st.caption(meta)
        else:
            colM1, colM2, colM3, colM4 = st.columns(4)
            colM1.metric("Elasticity", meta["elasticity"], help="% change in qty sold per 1% change in price. Negative = lower price sells more.")
            colM2.metric("Observed price range", f"${meta['observed_min_price']} – ${meta['observed_max_price']}")
            colM3.metric("Avg cost price used", f"${meta['cost_price_used']}" if meta['cost_price_used'] else "unknown")
            colM4.metric("Avg sell-through", f"{meta['avg_sell_through']:.0%}" if meta['avg_sell_through'] else "unknown")

            custom_price = st.number_input(
                "Check a specific retail price (optional)", min_value=0.0,
                value=float(meta["baseline_price"]), step=0.5,
            )
            scenarios_custom, _ = c.price_quantity_scenarios(weekly_sd, custom_price=custom_price)
            scenarios_custom = scenarios_custom.sort_values("retail_price")

            def highlight_range(row):
                if not row["in_observed_range"]:
                    return ["background-color: #4a2020"] * len(row)
                return [""] * len(row)

            st.dataframe(
                scenarios_custom.style.apply(highlight_range, axis=1).format({
                    "retail_price": "${:.1f}",
                    "est_weekly_qty_sold": "{:,.0f}",
                    "est_weekly_revenue": "${:,.0f}",
                    "est_weekly_cost": "${:,.0f}",
                    "est_weekly_profit": "${:,.0f}",
                    "recommended_order_qty": "{:,.0f}",
                }),
                width='stretch',
            )
            st.caption("Rows highlighted in red are outside the price range actually observed in your data — "
                       "treat these as extrapolation, not a validated measurement. "
                       "'Recommended order qty' scales estimated demand up by the average sell-through rate, "
                       "since not everything delivered sells.")

st.divider()

# ---------------------------------------------------------------
# Train + predict (cached)
# ---------------------------------------------------------------
data_fingerprint = f"{len(df)}_{cov['max_date']}"
with st.spinner("Training model..."):
    try:
        model, preds = get_model(data_fingerprint)
    except ValueError as e:
        st.error(str(e))
        st.stop()

log = c.load_log(c.LOG_PATH)

# ---------------------------------------------------------------
# Shop / product selector
# ---------------------------------------------------------------
st.header("Explore a shop + product")

shops = sorted(df[["shop_id", "shop_name"]].drop_duplicates().itertuples(index=False),
               key=lambda x: x.shop_id)
shop_options = {f"{s.shop_name} ({s.shop_id})": s.shop_id for s in shops}

colA, colB = st.columns(2)
with colA:
    shop_label = st.selectbox("Shop", list(shop_options.keys()))
    shop_id = shop_options[shop_label]

products_for_shop = sorted(df[df["shop_id"] == shop_id]["canonical_name"].unique())
with colB:
    canonical_name = st.selectbox("Product", products_for_shop)

# ---------------------------------------------------------------
# History chart + prediction
# ---------------------------------------------------------------
hist = feat_df[(feat_df["shop_id"] == shop_id) & (feat_df["canonical_name"] == canonical_name)]
hist = hist.sort_values("date")

pred_row = preds[(preds["shop_id"] == shop_id) & (preds["canonical_name"] == canonical_name)]

fig = go.Figure()
fig.add_trace(go.Scatter(x=hist["date"], y=hist["qty"], mode="lines", name="Actual sales"))
if not pred_row.empty:
    fig.add_trace(go.Scatter(
        x=[pred_row["target_date"].iloc[0]], y=[pred_row["predicted_qty"].iloc[0]],
        mode="markers", marker=dict(size=12, color="red", symbol="star"),
        name="Next-day prediction"
    ))
fig.update_layout(height=400, margin=dict(t=20, b=20), xaxis_title="Date", yaxis_title="Quantity sold")
st.plotly_chart(fig, width='stretch')

if not pred_row.empty:
    st.success(f"**Predicted sales for {pred_row['target_date'].iloc[0].date()}: "
               f"{pred_row['predicted_qty'].iloc[0]:.1f} units**")
else:
    st.warning("No prediction available for this shop+product combo (likely too little recent history, "
               f"or it hasn't sold in the last {c.ACTIVE_WINDOW_DAYS} days).")

# ---------------------------------------------------------------
# Accuracy history for this shop+product
# ---------------------------------------------------------------
st.subheader("Prediction accuracy over time")
if not log.empty:
    combo_log = log[(log["shop_id"] == shop_id) & (log["canonical_name"] == canonical_name)]
    actuals = df.groupby(["shop_id", "canonical_name", "date"], as_index=False)["qty"].sum()
    actuals = actuals.rename(columns={"date": "target_date", "qty": "actual_qty"})
    actuals["shop_id"] = actuals["shop_id"].astype(str)
    merged = combo_log.merge(actuals, on=["shop_id", "canonical_name", "target_date"], how="inner")

    if not merged.empty:
        merged = merged.sort_values("target_date")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=merged["target_date"], y=merged["actual_qty"], mode="lines+markers", name="Actual"))
        fig2.add_trace(go.Scatter(x=merged["target_date"], y=merged["predicted_qty"], mode="lines+markers", name="Predicted"))
        fig2.update_layout(height=300, margin=dict(t=20, b=20))
        st.plotly_chart(fig2, width='stretch')

        mae = (merged["predicted_qty"] - merged["actual_qty"]).abs().mean()
        st.caption(f"Mean absolute error for this shop+product so far: {mae:.2f} units "
                    f"(based on {len(merged)} scored prediction(s))")
    else:
        st.caption("No scored predictions yet for this combo — check back after the next data update.")
else:
    st.caption("No prediction history yet.")

st.divider()

# ---------------------------------------------------------------
# Overall accuracy summary (all products)
# ---------------------------------------------------------------
st.header("Overall accuracy (all shops & products)")
if not log.empty:
    actuals_all = df.groupby(["shop_id", "canonical_name", "date"], as_index=False)["qty"].sum()
    actuals_all = actuals_all.rename(columns={"date": "target_date", "qty": "actual_qty"})
    actuals_all["shop_id"] = actuals_all["shop_id"].astype(str)
    merged_all = log.merge(actuals_all, on=["shop_id", "canonical_name", "target_date"], how="inner")

    if not merged_all.empty:
        merged_all["abs_error"] = (merged_all["predicted_qty"] - merged_all["actual_qty"]).abs()
        merged_all["pct_error"] = (merged_all["abs_error"] / merged_all["actual_qty"].replace(0, pd.NA)) * 100

        c1, c2, c3 = st.columns(3)
        c1.metric("Predictions scored", len(merged_all))
        c2.metric("MAE (avg units off)", f"{merged_all['abs_error'].mean():.2f}")
        c3.metric("Median % error", f"{merged_all['pct_error'].median():.1f}%")

        with st.expander("Biggest misses"):
            st.dataframe(
                merged_all.sort_values("abs_error", ascending=False)
                .head(20)[["shop_id", "canonical_name", "target_date", "predicted_qty", "actual_qty", "abs_error"]]
            )
    else:
        st.caption("No scored predictions yet — check back after your next weekly update.")
else:
    st.caption("No predictions logged yet.")

st.divider()
st.caption(f"Data file: {c.EXCEL_PATH} · Alias mapping: {c.ALIAS_PATH} · Prediction log: {c.LOG_PATH}")
