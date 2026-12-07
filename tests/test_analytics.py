"""Automated unit and integration tests for analytics.py and app logic."""

from __future__ import annotations

import io
import pandas as pd
import pytest

from analytics import (
    REQUIRED_COLUMNS,
    ScenarioInputs,
    compute_kpis,
    generate_management_insights,
    load_and_clean_csv,
    simulate_scenario,
    solve_goal_seek,
)


def _make_sample_csv_bytes() -> bytes:
    rows = [
        {
            "Order_ID": "X1",
            "Order_Date": "10/01/2025",
            "Order_Hour": 10,
            "City": "Bangalore",
            "Category": "Widgets",
            "Product": "WidgetA",
            "Sales_Channel": "App",
            "Campaign": "PromoAlpha",
            "Units": 2,
            "List_Price_INR": 1000,
            "Discount_Pct": 20.0,
            "Gross_Sales_INR": 2000,
            "Net_Sales_INR": 1600.0,
            "Unit_Cost_INR": 500.0,
            "Delivery_Cost_INR": 100.0,
            "Return_Handling_Cost_INR": 0.0,
            "Delivery_Distance_km": 5.0,
            "Promised_Delivery_Hours": 24,
            "Actual_Delivery_Hours": 20.0,
            "Returned": "No",
            "Return_Reason": "",
            "Customer_Rating": 4.5,
            "Contribution_Profit_INR": 500.0,
        },
        {
            "Order_ID": "X2",
            "Order_Date": "10/02/2025",
            "Order_Hour": 14,
            "City": "Bengaluru",
            "Category": "Gadgets",
            "Product": "GadgetB",
            "Sales_Channel": "Website",
            "Campaign": "PromoBeta",
            "Units": 1,
            "List_Price_INR": 1000,
            "Discount_Pct": 10.0,
            "Gross_Sales_INR": 1000,
            "Net_Sales_INR": 900.0,
            "Unit_Cost_INR": 400.0,
            "Delivery_Cost_INR": 80.0,
            "Return_Handling_Cost_INR": 50.0,
            "Delivery_Distance_km": 8.0,
            "Promised_Delivery_Hours": 24,
            "Actual_Delivery_Hours": 30.0,
            "Returned": "Yes",
            "Return_Reason": "Quality",
            "Customer_Rating": 2.0,
            "Contribution_Profit_INR": -530.0,
        },
    ]
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_load_and_clean_csv_reconciles_and_standardizes():
    df, report = load_and_clean_csv(_make_sample_csv_bytes())
    assert report.total_rows_clean == 2
    assert report.standardized_city_count == 1
    assert (df["City"] == "Bengaluru").all()
    assert report.reconciliation_max_diff_inr < 1e-6

    kpis = compute_kpis(df)
    assert kpis["gross_sales"] == pytest.approx(3000.0)
    assert kpis["net_sales"] == pytest.approx(2500.0)
    assert kpis["realized_revenue"] == pytest.approx(1600.0)
    assert kpis["contribution_profit"] == pytest.approx(-30.0)
    assert kpis["return_rate_pct"] == pytest.approx(50.0)
    assert kpis["late_delivery_rate_pct"] == pytest.approx(50.0)


def test_missing_required_column_raises_value_error():
    df = pd.read_csv(io.BytesIO(_make_sample_csv_bytes())).drop(columns=["Campaign"])
    bad_bytes = df.to_csv(index=False).encode("utf-8")
    with pytest.raises(ValueError, match="Missing required column"):
        load_and_clean_csv(bad_bytes)


def test_empty_file_raises_value_error():
    with pytest.raises(ValueError, match="empty"):
        load_and_clean_csv(b"")


def test_empty_filtered_dataframe_returns_zero_kpis():
    df, _ = load_and_clean_csv(_make_sample_csv_bytes())
    empty_df = df.iloc[0:0]
    kpis = compute_kpis(empty_df)
    assert kpis["orders"] == 0.0
    assert kpis["contribution_profit"] == 0.0
    insights = generate_management_insights(empty_df)
    assert "No orders match" in insights[0]


def test_dynamic_insights_reflect_uploaded_names():
    df, _ = load_and_clean_csv(_make_sample_csv_bytes())
    text = "\n".join(generate_management_insights(df))
    assert "PromoAlpha" in text
    assert "PromoBeta" in text
    assert "MegaFest" not in text


def test_zero_change_scenario_matches_baseline_exactly():
    df, _ = load_and_clean_csv(_make_sample_csv_bytes())
    base = compute_kpis(df)
    scen = simulate_scenario(df, ScenarioInputs())
    assert scen["realized_revenue"] == pytest.approx(base["realized_revenue"])
    assert scen["contribution_profit"] == pytest.approx(base["contribution_profit"])
    assert scen["margin_realized_pct"] == pytest.approx(base["margin_realized_pct"])
    assert scen["return_rate_pct"] == pytest.approx(base["return_rate_pct"])


def test_goal_seek_statuses():
    df, _ = load_and_clean_csv(_make_sample_csv_bytes())
    bounds = {
        "discount_pp_delta": (-10.0, 0.0),
        "return_rate_rel_pct": (-50.0, 0.0),
        "delivery_cost_pct_delta": (-20.0, 0.0),
        "unit_cost_pct_delta": (0.0, 0.0),
        "return_handling_pct_delta": (0.0, 0.0),
    }

    already = solve_goal_seek(df, "profit", -50.0, bounds)
    assert already.status == "already_achieved"

    feasible = solve_goal_seek(df, "profit", 300.0, bounds)
    assert feasible.status == "found"
    assert feasible.achieved_value >= 300.0 - 1e-4

    impossible = solve_goal_seek(df, "profit", 50000.0, bounds)
    assert impossible.status == "proven_unattainable"
