"""Interactive Management Decision-Support Web Application (Streamlit)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    REQUIRED_COLUMNS,
    ScenarioInputs,
    compute_kpis,
    generate_management_insights,
    load_and_clean_csv,
    simulate_scenario,
    solve_goal_seek,
    summarize_by_dimension,
)

st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _clear_upload_state() -> None:
    """Remove any uploaded dataset and derived state from the current session."""
    for key in ("uploaded_file_sig", "clean_df", "dq_report", "upload_error"):
        st.session_state.pop(key, None)


def _format_inr(value: float) -> str:
    return f"₹{value:,.0f}"


def main() -> None:
    st.title("📊 E-Commerce Profitability Decision-Support System")
    st.caption(
        "Interactive diagnostic analytics, what-if scenario modeling, and goal-seeking "
        "for management decision support."
    )

    st.info(
        "**Privacy Notice:** Please do not upload confidential, proprietary, or personal "
        "customer data to this public classroom application. Uploaded files are processed "
        "exclusively in server memory for your current browser session and are never saved "
        "to disk, cached across sessions, or sent to external services."
    )

    with st.sidebar:
        st.header("1. Upload Dataset")
        uploaded_file = st.file_uploader(
            "Upload an e-commerce orders CSV file",
            type=["csv"],
            help="Any compatible CSV with the required order schema is supported.",
        )

    if uploaded_file is None:
        _clear_upload_state()
        st.markdown("### Get Started")
        st.write(
            "Upload a compatible order-level CSV file using the **Upload Dataset** control "
            "in the left sidebar to begin analyzing sales, returns, delivery performance, and profitability."
        )
        with st.expander("Required CSV Columns"):
            st.code(", ".join(REQUIRED_COLUMNS), language="text")
        return

    file_sig = (uploaded_file.name, uploaded_file.size)
    if st.session_state.get("uploaded_file_sig") != file_sig:
        _clear_upload_state()
        st.session_state["uploaded_file_sig"] = file_sig
        try:
            clean_df, dq_report = load_and_clean_csv(uploaded_file.getvalue())
            st.session_state["clean_df"] = clean_df
            st.session_state["dq_report"] = dq_report
        except ValueError as err:
            st.session_state["upload_error"] = str(err)

    if "upload_error" in st.session_state:
        st.error(f"**Invalid Dataset:** {st.session_state['upload_error']}")
        with st.expander("Required CSV Columns"):
            st.code(", ".join(REQUIRED_COLUMNS), language="text")
        return

    df: pd.DataFrame = st.session_state["clean_df"]
    dq = st.session_state["dq_report"]

    # Sidebar Filters
    with st.sidebar:
        st.header("2. Segment Filters")
        min_date = df["Order_Date_Parsed"].min().date()
        max_date = df["Order_Date_Parsed"].max().date()
        date_range = st.date_input(
            "Order Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        cities = sorted(df["City"].dropna().unique().tolist())
        sel_cities = st.multiselect("City", options=cities, default=cities)

        categories = sorted(df["Category"].dropna().unique().tolist())
        sel_categories = st.multiselect("Category", options=categories, default=categories)

        products = sorted(
            df.loc[df["Category"].isin(sel_categories), "Product"].dropna().unique().tolist()
        )
        sel_products = st.multiselect("Product", options=products, default=products)

        channels = sorted(df["Sales_Channel"].dropna().unique().tolist())
        sel_channels = st.multiselect("Sales Channel", options=channels, default=channels)

        campaigns = sorted(df["Campaign"].dropna().unique().tolist())
        sel_campaigns = st.multiselect("Campaign", options=campaigns, default=campaigns)

        return_filter = st.selectbox(
            "Return Status", options=["All Orders", "Not Returned Only", "Returned Only"]
        )

    # Apply filters
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_date, max_date

    mask = (
        (df["Order_Date_Parsed"].dt.date >= start_d)
        & (df["Order_Date_Parsed"].dt.date <= end_d)
        & (df["City"].isin(sel_cities))
        & (df["Category"].isin(sel_categories))
        & (df["Product"].isin(sel_products))
        & (df["Sales_Channel"].isin(sel_channels))
        & (df["Campaign"].isin(sel_campaigns))
    )
    if return_filter == "Not Returned Only":
        mask &= ~df["Is_Returned"]
    elif return_filter == "Returned Only":
        mask &= df["Is_Returned"]

    filtered_df = df.loc[mask].copy()

    if filtered_df.empty:
        st.warning(
            "No orders match the current filter criteria. Please broaden one or more filters in the sidebar."
        )
        return

    kpis = compute_kpis(filtered_df)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📈 Executive Dashboard",
            "🔍 Profitability Diagnostics",
            "🎛️ What-If & Goal Seek",
            "🧭 Managerial Decision Support",
        ]
    )

    # =========================================================================
    # TAB 1: EXECUTIVE DASHBOARD
    # =========================================================================
    with tab1:
        st.subheader("Actual Historical Performance (Filtered Selection)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Gross Sales", _format_inr(kpis["gross_sales"]), f"{int(kpis['orders']):,} orders")
        c2.metric(
            "Realized Revenue",
            _format_inr(kpis["realized_revenue"]),
            f"Net Sales: {_format_inr(kpis['net_sales'])}",
        )
        c3.metric(
            "Contribution Profit",
            _format_inr(kpis["contribution_profit"]),
            f"{kpis['margin_realized_pct']:.1f}% margin (realized)",
        )
        c4.metric(
            "Return Rate",
            f"{kpis['return_rate_pct']:.1f}%",
            f"Refunds: {_format_inr(kpis['refunded_sales'])}",
            delta_color="inverse",
        )

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Avg Discount", f"{kpis['avg_discount_pct']:.1f}%", _format_inr(kpis["discount_amount"]))
        c6.metric("Late Delivery Rate", f"{kpis['late_delivery_rate_pct']:.1f}%", f"Avg delay: {kpis['avg_delivery_delay_hours']:+.1f} hrs")
        rating_str = f"{kpis['avg_rating']:.2f} / 5.0" if not np.isnan(kpis["avg_rating"]) else "N/A"
        c7.metric("Customer Rating", rating_str)
        c8.metric("Margin on Net Sales", f"{kpis['margin_net_sales_pct']:.1f}%", "Before return refunds")

        with st.expander("Financial Definitions, Reconciliation & Data Quality"):
            st.markdown(
                f"""
- **Gross Sales** = `Units × List_Price_INR` ({_format_inr(kpis['gross_sales'])})
- **Net Sales (pre-return)** = `Gross_Sales_INR` after `Discount_Pct` ({_format_inr(kpis['net_sales'])})
- **Realized Revenue** = `Net_Sales_INR` for non-returned orders; returned orders are refunded in full (`0` realized revenue) ({_format_inr(kpis['realized_revenue'])})
- **Contribution Profit** = `Realized_Revenue_INR − (Units × Unit_Cost_INR) − Delivery_Cost_INR − Return_Handling_Cost_INR` ({_format_inr(kpis['contribution_profit'])})
- **Profit Margin (Primary)** = `Contribution Profit / Realized Revenue` (**{kpis['margin_realized_pct']:.2f}%**). Margin on pre-return Net Sales is **{kpis['margin_net_sales_pct']:.2f}%**.
- **Data Quality Audit**: Loaded **{dq.total_rows_clean:,}** valid rows (dropped {dq.dropped_invalid_rows:,} invalid), standardized **{dq.standardized_city_count:,}** city names, **{dq.duplicate_order_ids:,}** duplicate Order IDs, **{dq.missing_ratings_count:,}** missing ratings, max accounting reconciliation diff = `₹{dq.reconciliation_max_diff_inr:.4f}`.
                """
            )

        # Financial Waterfall Chart
        st.markdown("#### Revenue-to-Profit Reconciliation Waterfall")
        wf_fig = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=[
                    "absolute",
                    "relative",
                    "total",
                    "relative",
                    "total",
                    "relative",
                    "relative",
                    "relative",
                    "total",
                ],
                x=[
                    "Gross Sales",
                    "Discounts",
                    "Net Sales",
                    "Refunded Returns",
                    "Realized Revenue",
                    "COGS",
                    "Delivery Cost",
                    "Return Handling",
                    "Contribution Profit",
                ],
                y=[
                    kpis["gross_sales"],
                    -kpis["discount_amount"],
                    0,
                    -kpis["refunded_sales"],
                    0,
                    -kpis["cogs"],
                    -kpis["delivery_cost"],
                    -kpis["return_handling_cost"],
                    0,
                ],
                connector={"line": {"color": "rgb(120, 120, 120)"}},
                decreasing={"marker": {"color": "#d62728"}},
                increasing={"marker": {"color": "#2ca02c"}},
                totals={"marker": {"color": "#1f77b4"}},
            )
        )
        wf_fig.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20), yaxis_title="INR (₹)")
        st.plotly_chart(wf_fig, use_container_width=True)

        # Management Insights
        st.markdown("### Management Insights")
        for item in generate_management_insights(filtered_df):
            st.markdown(f"- {item}")

    # =========================================================================
    # TAB 2: PROFITABILITY DIAGNOSTICS
    # =========================================================================
    with tab2:
        st.subheader("Profitability Breakdown Across Business Segments")
        dim_choice = st.selectbox(
            "Analyze by Dimension",
            options=["Campaign", "Category", "Product", "Sales_Channel", "City"],
            index=0,
        )
        dim_df = summarize_by_dimension(filtered_df, dim_choice)

        col_a, col_b = st.columns(2)
        with col_a:
            fig_prof = px.bar(
                dim_df,
                x="Contribution_Profit_INR",
                y=dim_choice,
                orientation="h",
                color="Profit_Margin_Pct",
                color_continuous_scale="RdYlGn",
                title=f"Contribution Profit & Margin (%) by {dim_choice}",
                labels={"Contribution_Profit_INR": "Contribution Profit (₹)", "Profit_Margin_Pct": "Margin %"},
            )
            fig_prof.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_prof, use_container_width=True)

        with col_b:
            fig_ret = px.scatter(
                dim_df,
                x="Avg_Discount_Pct",
                y="Return_Rate_Pct",
                size="Orders",
                color="Profit_Margin_Pct",
                text=dim_choice,
                color_continuous_scale="RdYlGn",
                title=f"Discount % vs Return Rate % by {dim_choice}",
                labels={
                    "Avg_Discount_Pct": "Avg Discount (%)",
                    "Return_Rate_Pct": "Return Rate (%)",
                    "Profit_Margin_Pct": "Margin %",
                },
            )
            fig_ret.update_traces(textposition="top center")
            fig_ret.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_ret, use_container_width=True)

        st.dataframe(
            dim_df.sort_values("Contribution_Profit_INR", ascending=False).style.format(
                {
                    "Orders": "{:,.0f}",
                    "Units": "{:,.0f}",
                    "Gross_Sales_INR": "₹{:,.0f}",
                    "Net_Sales_INR": "₹{:,.0f}",
                    "Realized_Revenue_INR": "₹{:,.0f}",
                    "Contribution_Profit_INR": "₹{:,.0f}",
                    "Profit_Margin_Pct": "{:.1f}%",
                    "Avg_Discount_Pct": "{:.1f}%",
                    "Return_Rate_Pct": "{:.1f}%",
                    "Late_Delivery_Rate_Pct": "{:.1f}%",
                    "Avg_Rating": "{:.2f}",
                }
            ),
            use_container_width=True,
        )

        # Delivery & Return Diagnostics
        st.markdown("#### Delivery Performance & Return Drivers")
        col_c, col_d = st.columns(2)
        with col_c:
            deliv_comp = (
                filtered_df.assign(
                    Delivery_Status=np.where(filtered_df["Is_Late"], "Late Delivery", "On-Time Delivery")
                )
                .groupby("Delivery_Status", as_index=False)
                .agg(
                    Orders=("Order_ID", "count"),
                    Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
                    Avg_Rating=("Customer_Rating", "mean"),
                    Profit_Margin_Pct=(
                        "Contribution_Profit_INR",
                        lambda s: float(
                            s.sum()
                            / max(filtered_df.loc[s.index, "Realized_Revenue_INR"].sum(), 1e-9)
                            * 100.0
                        ),
                    ),
                )
            )
            fig_deliv = px.bar(
                deliv_comp,
                x="Delivery_Status",
                y="Return_Rate_Pct",
                color="Delivery_Status",
                text_auto=".1f",
                title="Return Rate (%): On-Time vs Late Delivery",
                labels={"Return_Rate_Pct": "Return Rate (%)"},
            )
            fig_deliv.update_layout(height=340, showlegend=False)
            st.plotly_chart(fig_deliv, use_container_width=True)

        with col_d:
            ret_only = filtered_df[filtered_df["Is_Returned"]]
            if ret_only.empty:
                st.info("No returned orders in the current selection.")
            else:
                reason_df = (
                    ret_only.groupby("Return_Reason_Clean", as_index=False)
                    .agg(
                        Returns=("Order_ID", "count"),
                        Lost_Profit_INR=("Contribution_Profit_INR", "sum"),
                    )
                    .sort_values("Returns", ascending=False)
                )
                fig_reason = px.bar(
                    reason_df,
                    x="Returns",
                    y="Return_Reason_Clean",
                    orientation="h",
                    title="Return Volume by Reason",
                    labels={"Return_Reason_Clean": "Return Reason"},
                )
                fig_reason.update_layout(height=340)
                st.plotly_chart(fig_reason, use_container_width=True)

    # =========================================================================
    # TAB 3: WHAT-IF & GOAL SEEK
    # =========================================================================
    with tab3:
        st.subheader("What-If Scenario Simulator (Hypothetical Estimates)")
        st.caption(
            "Adjust operational and pricing levers below to estimate their impact on profitability. "
            "All interactions (e.g., fewer returns earning the new discounted price) are reconciled "
            "without double-counting. Historical associations do not guarantee causal outcomes."
        )

        scope_col1, scope_col2 = st.columns([1, 2])
        with scope_col1:
            apply_scope = st.selectbox(
                "Apply Scenario To",
                options=["All Filtered Orders", "Specific Campaign", "Specific Category"],
            )
        target_mask = pd.Series(True, index=filtered_df.index)
        with scope_col2:
            if apply_scope == "Specific Campaign":
                chosen_camp = st.selectbox("Select Campaign", options=sorted(filtered_df["Campaign"].unique()))
                target_mask = filtered_df["Campaign"] == chosen_camp
            elif apply_scope == "Specific Category":
                chosen_cat = st.selectbox("Select Category", options=sorted(filtered_df["Category"].unique()))
                target_mask = filtered_df["Category"] == chosen_cat

        target_df = filtered_df.loc[target_mask]
        untouched_df = filtered_df.loc[~target_mask]

        s1, s2, s3 = st.columns(3)
        with s1:
            disc_delta = st.slider("Discount Rate Change (pp)", -25.0, 15.0, 0.0, 0.5)
            ret_delta = st.slider("Return Rate Change (% relative)", -80.0, 30.0, 0.0, 2.5)
        with s2:
            deliv_delta = st.slider("Delivery Cost Change (%)", -40.0, 20.0, 0.0, 1.0)
            unit_cost_delta = st.slider("Unit Cost / COGS Change (%)", -25.0, 20.0, 0.0, 1.0)
        with s3:
            ret_hand_delta = st.slider("Return Handling Cost Change (%)", -50.0, 20.0, 0.0, 2.5)
            vol_delta = st.slider("Assumed Order Volume Change (%)", -30.0, 30.0, 0.0, 1.0)

        scen_inputs = ScenarioInputs(
            discount_pp_delta=disc_delta,
            return_rate_rel_pct=ret_delta,
            delivery_cost_pct_delta=deliv_delta,
            unit_cost_pct_delta=unit_cost_delta,
            return_handling_pct_delta=ret_hand_delta,
            order_volume_pct_delta=vol_delta,
        )
        part_scen = simulate_scenario(target_df, scen_inputs)
        untouched_base = simulate_scenario(untouched_df, ScenarioInputs())
        total_scen = {
            key: part_scen[key] + untouched_base[key]
            for key in (
                "orders",
                "units",
                "gross_sales",
                "discount_amount",
                "net_sales",
                "refunded_sales",
                "realized_revenue",
                "cogs",
                "delivery_cost",
                "return_handling_cost",
                "contribution_profit",
            )
        }
        total_scen["margin_realized_pct"] = (
            total_scen["contribution_profit"] / total_scen["realized_revenue"] * 100.0
            if total_scen["realized_revenue"] > 0
            else 0.0
        )
        total_scen["return_rate_pct"] = (
            (part_scen["return_rate_pct"] * len(target_df) + untouched_base.get("return_rate_pct", 0.0) * len(untouched_df))
            / max(len(filtered_df), 1)
        )

        # Comparison metrics
        st.markdown("#### Baseline (Actual) vs Scenario (Hypothetical)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Realized Revenue",
            _format_inr(total_scen["realized_revenue"]),
            _format_inr(total_scen["realized_revenue"] - kpis["realized_revenue"]),
        )
        m2.metric(
            "Contribution Profit",
            _format_inr(total_scen["contribution_profit"]),
            _format_inr(total_scen["contribution_profit"] - kpis["contribution_profit"]),
        )
        m3.metric(
            "Profit Margin (Realized)",
            f"{total_scen['margin_realized_pct']:.2f}%",
            f"{total_scen['margin_realized_pct'] - kpis['margin_realized_pct']:+.2f} pp",
        )
        m4.metric(
            "Return Rate",
            f"{total_scen['return_rate_pct']:.2f}%",
            f"{total_scen['return_rate_pct'] - kpis['return_rate_pct']:+.2f} pp",
            delta_color="inverse",
        )

        # Goal-Seeking Section
        st.markdown("---")
        st.subheader("🎯 Goal-Seeking Assistant")
        st.write(
            "Specify a target profit or profit margin (on realized revenue) for the selected scope, "
            "and choose which levers management is willing to adjust."
        )
        gs1, gs2 = st.columns(2)
        with gs1:
            gs_metric = st.radio(
                "Target Metric",
                options=["Target Profit Margin (%)", "Target Contribution Profit (INR)"],
                horizontal=True,
            )
            if gs_metric == "Target Profit Margin (%)":
                default_margin = round(kpis["margin_realized_pct"] + 5.0, 1)
                target_val = st.number_input("Target Margin (%)", min_value=-50.0, max_value=80.0, value=float(default_margin), step=0.5)
                metric_code = "margin_pct"
            else:
                default_profit = round(kpis["contribution_profit"] * 1.25, -3)
                target_val = st.number_input("Target Contribution Profit (₹)", value=float(default_profit), step=50000.0)
                metric_code = "profit"

        with gs2:
            use_disc = st.checkbox("Allow Discount Reduction (up to -20 pp)", value=True)
            use_ret = st.checkbox("Allow Return Rate Reduction (up to -50% relative)", value=True)
            use_deliv = st.checkbox("Allow Delivery Cost Reduction (up to -25%)", value=True)
            use_cogs = st.checkbox("Allow Unit Cost / COGS Reduction (up to -10%)", value=False)

        bounds = {
            "discount_pp_delta": (-20.0, 0.0) if use_disc else (0.0, 0.0),
            "return_rate_rel_pct": (-50.0, 0.0) if use_ret else (0.0, 0.0),
            "delivery_cost_pct_delta": (-25.0, 0.0) if use_deliv else (0.0, 0.0),
            "unit_cost_pct_delta": (-10.0, 0.0) if use_cogs else (0.0, 0.0),
            "return_handling_pct_delta": (0.0, 0.0),
        }

        if st.button("Find Feasible Plan", type="primary"):
            gs_res = solve_goal_seek(
                filtered_df,
                target_metric=metric_code,
                target_value=float(target_val),
                bounds=bounds,
                order_volume_pct_delta=vol_delta,
            )
            if gs_res.status in ("found", "already_achieved"):
                st.success(gs_res.message)
                if gs_res.recommended_inputs is not None:
                    ri = gs_res.recommended_inputs
                    st.markdown(
                        f"""
**Suggested Lever Adjustments (under constant-volume assumption unless volume slider is set):**
- Discount Rate Change: **{ri.discount_pp_delta:+.2f} pp**
- Return Rate Change (relative): **{ri.return_rate_rel_pct:+.1f}%**
- Delivery Cost Change: **{ri.delivery_cost_pct_delta:+.1f}%**
- Unit Cost Change: **{ri.unit_cost_pct_delta:+.1f}%**
- Resulting Estimated Profit: **{_format_inr(gs_res.scenario_summary['contribution_profit'])}** ({gs_res.scenario_summary['margin_realized_pct']:.2f}% margin)
                        """
                    )
            elif gs_res.status == "proven_unattainable":
                st.error(gs_res.message)
            else:
                st.warning(gs_res.message)

    # =========================================================================
    # TAB 4: MANAGERIAL DECISION SUPPORT
    # =========================================================================
    with tab4:
        st.subheader("Prioritized Intervention Opportunities")
        st.write(
            "Segments below are ranked by lowest contribution profit and margin in the current dataset "
            "to help management focus interventions where profit leakage is largest."
        )

        # Single-lever sensitivity table computed dynamically
        levers = [
            ("Reduce Discounts by 5 pp", ScenarioInputs(discount_pp_delta=-5.0)),
            ("Reduce Return Rate by 25% (relative)", ScenarioInputs(return_rate_rel_pct=-25.0)),
            ("Reduce Delivery Cost by 15%", ScenarioInputs(delivery_cost_pct_delta=-15.0)),
            ("Reduce Unit Cost (COGS) by 5%", ScenarioInputs(unit_cost_pct_delta=-5.0)),
        ]
        sens_rows = []
        for name, inp in levers:
            res = simulate_scenario(filtered_df, inp)
            sens_rows.append(
                {
                    "Potential Lever": name,
                    "Estimated Profit Impact (₹)": res["contribution_profit"] - kpis["contribution_profit"],
                    "New Estimated Profit (₹)": res["contribution_profit"],
                    "New Margin (%)": res["margin_realized_pct"],
                }
            )
        sens_df = pd.DataFrame(sens_rows).sort_values("Estimated Profit Impact (₹)", ascending=False)
        st.markdown("#### Estimated Single-Lever Sensitivity (Current Selection)")
        st.dataframe(
            sens_df.style.format(
                {
                    "Estimated Profit Impact (₹)": "₹{:,.0f}",
                    "New Estimated Profit (₹)": "₹{:,.0f}",
                    "New Margin (%)": "{:.2f}%",
                }
            ),
            use_container_width=True,
        )

        st.markdown("#### Lowest-Profit Segments to Prioritize")
        for dim in ("Campaign", "Product", "Category", "Sales_Channel"):
            seg = summarize_by_dimension(filtered_df, dim).head(3)
            with st.expander(f"Bottom {dim}s by Contribution Profit"):
                st.dataframe(
                    seg[
                        [
                            dim,
                            "Orders",
                            "Realized_Revenue_INR",
                            "Contribution_Profit_INR",
                            "Profit_Margin_Pct",
                            "Avg_Discount_Pct",
                            "Return_Rate_Pct",
                            "Late_Delivery_Rate_Pct",
                        ]
                    ].style.format(
                        {
                            "Orders": "{:,.0f}",
                            "Realized_Revenue_INR": "₹{:,.0f}",
                            "Contribution_Profit_INR": "₹{:,.0f}",
                            "Profit_Margin_Pct": "{:.1f}%",
                            "Avg_Discount_Pct": "{:.1f}%",
                            "Return_Rate_Pct": "{:.1f}%",
                            "Late_Delivery_Rate_Pct": "{:.1f}%",
                        }
                    ),
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
