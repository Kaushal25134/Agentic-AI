"""Core data validation, financial reconciliation, analytics, and simulation logic.

All functions operate strictly in memory on pandas DataFrames with no disk writes,
no external API calls, and no hard-coded dataset values.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Order_ID",
    "Order_Date",
    "Order_Hour",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Return_Reason",
    "Customer_Rating",
    "Contribution_Profit_INR",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "Order_Hour",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Customer_Rating",
    "Contribution_Profit_INR",
)

CRITICAL_NUMERIC_COLUMNS: tuple[str, ...] = (
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Contribution_Profit_INR",
)

STRING_COLUMNS: tuple[str, ...] = (
    "Order_ID",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Returned",
    "Return_Reason",
)

CITY_SYNONYMS: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
}


@dataclass(frozen=True)
class DataQualityReport:
    """Summary of cleaning actions and data quality observations."""

    total_rows_raw: int
    total_rows_clean: int
    dropped_invalid_rows: int
    duplicate_order_ids: int
    standardized_city_count: int
    missing_ratings_count: int
    reconciliation_max_diff_inr: float


@dataclass(frozen=True)
class ScenarioInputs:
    """Decision variable adjustments for What-If simulation."""

    discount_pp_delta: float = 0.0
    return_rate_rel_pct: float = 0.0
    delivery_cost_pct_delta: float = 0.0
    unit_cost_pct_delta: float = 0.0
    return_handling_pct_delta: float = 0.0
    order_volume_pct_delta: float = 0.0


@dataclass(frozen=True)
class GoalSeekResult:
    """Result of goal-seeking optimization over bounded decision variables."""

    status: str  # "already_achieved" | "found" | "proven_unattainable" | "not_found"
    message: str
    target_metric: str  # "profit" | "margin_pct"
    target_value: float
    achieved_value: float
    max_attainable_value: float
    recommended_inputs: ScenarioInputs | None
    scenario_summary: dict[str, float] | None


def load_and_clean_csv(file_bytes: bytes) -> tuple[pd.DataFrame, DataQualityReport]:
    """Read raw CSV bytes in memory, validate schema/types, and clean data quality issues."""
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    try:
        raw_df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not parse CSV file: {exc}") from exc

    if raw_df.empty:
        raise ValueError("The uploaded CSV contains headers but zero data rows.")

    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    df = raw_df.copy()
    total_rows_raw = len(df)

    for col in STRING_COLUMNS:
        mask = df[col].notna()
        df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

    # Normalize known city naming variants (e.g. Bangalore -> Bengaluru)
    city_lower = df["City"].astype(str).str.lower()
    standardized_city_count = int(city_lower.isin(CITY_SYNONYMS).sum())
    df["City"] = np.where(
        city_lower.isin(CITY_SYNONYMS),
        city_lower.map(CITY_SYNONYMS),
        df["City"],
    )

    # Parse dates
    df["Order_Date_Parsed"] = pd.to_datetime(df["Order_Date"], errors="coerce")

    # Coerce numeric columns
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with invalid dates or missing critical numeric values
    valid_mask = df["Order_Date_Parsed"].notna()
    for col in CRITICAL_NUMERIC_COLUMNS:
        valid_mask &= df[col].notna()
    valid_mask &= df["Units"] > 0

    dropped_invalid_rows = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()
    if df.empty:
        raise ValueError(
            "No valid rows remain after validating dates and numeric financial fields."
        )

    duplicate_order_ids = int(df["Order_ID"].duplicated().sum())
    missing_ratings_count = int(df["Customer_Rating"].isna().sum())

    # Standardize return flag and derived financial & operational fields
    ret_norm = df["Returned"].astype(str).str.strip().str.lower()
    df["Is_Returned"] = ret_norm.isin(["yes", "true", "1", "y"])
    df["Return_Reason_Clean"] = np.where(
        df["Is_Returned"],
        df["Return_Reason"].fillna("Unspecified").replace({"": "Unspecified", "nan": "Unspecified"}),
        "Not Returned",
    )

    df["COGS_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["Refunded_Sales_INR"] = np.where(df["Is_Returned"], df["Net_Sales_INR"], 0.0)
    df["Realized_Revenue_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["Reconciled_Profit_INR"] = (
        df["Realized_Revenue_INR"]
        - df["COGS_INR"]
        - df["Delivery_Cost_INR"]
        - df["Return_Handling_Cost_INR"]
    )
    reconciliation_max_diff_inr = float(
        (df["Contribution_Profit_INR"] - df["Reconciled_Profit_INR"]).abs().max()
    )

    df["Delivery_Delay_Hours"] = (
        df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    )
    df["Is_Late"] = df["Delivery_Delay_Hours"] > 0

    report = DataQualityReport(
        total_rows_raw=total_rows_raw,
        total_rows_clean=len(df),
        dropped_invalid_rows=dropped_invalid_rows,
        duplicate_order_ids=duplicate_order_ids,
        standardized_city_count=standardized_city_count,
        missing_ratings_count=missing_ratings_count,
        reconciliation_max_diff_inr=reconciliation_max_diff_inr,
    )
    return df, report


def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Compute reconciled financial and operational KPIs for a DataFrame."""
    if df.empty:
        return {
            "orders": 0.0,
            "units": 0.0,
            "gross_sales": 0.0,
            "discount_amount": 0.0,
            "avg_discount_pct": 0.0,
            "net_sales": 0.0,
            "refunded_sales": 0.0,
            "realized_revenue": 0.0,
            "cogs": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "reconciled_profit": 0.0,
            "margin_realized_pct": 0.0,
            "margin_net_sales_pct": 0.0,
            "return_rate_pct": 0.0,
            "late_delivery_rate_pct": 0.0,
            "avg_rating": np.nan,
            "avg_delivery_delay_hours": 0.0,
        }

    gross_sales = float(df["Gross_Sales_INR"].sum())
    discount_amount = float(df["Discount_Amount_INR"].sum())
    net_sales = float(df["Net_Sales_INR"].sum())
    refunded_sales = float(df["Refunded_Sales_INR"].sum())
    realized_revenue = float(df["Realized_Revenue_INR"].sum())
    cogs = float(df["COGS_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    contribution_profit = float(df["Contribution_Profit_INR"].sum())
    reconciled_profit = float(df["Reconciled_Profit_INR"].sum())

    margin_realized_pct = (
        (contribution_profit / realized_revenue * 100.0)
        if realized_revenue > 0
        else 0.0
    )
    margin_net_sales_pct = (
        (contribution_profit / net_sales * 100.0) if net_sales > 0 else 0.0
    )

    return {
        "orders": float(len(df)),
        "units": float(df["Units"].sum()),
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "avg_discount_pct": float(df["Discount_Pct"].mean()),
        "net_sales": net_sales,
        "refunded_sales": refunded_sales,
        "realized_revenue": realized_revenue,
        "cogs": cogs,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "contribution_profit": contribution_profit,
        "reconciled_profit": reconciled_profit,
        "margin_realized_pct": margin_realized_pct,
        "margin_net_sales_pct": margin_net_sales_pct,
        "return_rate_pct": float(df["Is_Returned"].mean() * 100.0),
        "late_delivery_rate_pct": float(df["Is_Late"].mean() * 100.0),
        "avg_rating": float(df["Customer_Rating"].mean())
        if df["Customer_Rating"].notna().any()
        else np.nan,
        "avg_delivery_delay_hours": float(df["Delivery_Delay_Hours"].mean()),
    }


def summarize_by_dimension(df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """Aggregate financial and operational metrics by a chosen categorical column."""
    if df.empty or dimension not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby(dimension, dropna=False)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Refunded_Sales_INR=("Refunded_Sales_INR", "sum"),
            Realized_Revenue_INR=("Realized_Revenue_INR", "sum"),
            COGS_INR=("COGS_INR", "sum"),
            Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
            Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Late_Delivery_Rate_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )
    grouped["Profit_Margin_Pct"] = np.where(
        grouped["Realized_Revenue_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Realized_Revenue_INR"] * 100.0,
        0.0,
    )
    grouped["Net_Sales_Margin_Pct"] = np.where(
        grouped["Net_Sales_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Net_Sales_INR"] * 100.0,
        0.0,
    )
    return grouped.sort_values("Contribution_Profit_INR", ascending=True)


def generate_management_insights(df: pd.DataFrame) -> list[str]:
    """Compute data-driven managerial insights dynamically from the active DataFrame."""
    if df.empty:
        return ["No orders match the current filter selection."]

    insights: list[str] = []
    kpis = compute_kpis(df)

    insights.append(
        f"Across {int(kpis['orders']):,} orders ({int(kpis['units']):,} units), "
        f"gross sales of INR {kpis['gross_sales']:,.0f} convert to INR {kpis['net_sales']:,.0f} "
        f"after discounts (INR {kpis['discount_amount']:,.0f}, avg {kpis['avg_discount_pct']:.1f}%) "
        f"and INR {kpis['realized_revenue']:,.0f} in realized revenue after INR {kpis['refunded_sales']:,.0f} "
        f"in refunded returns ({kpis['return_rate_pct']:.1f}% return rate). "
        f"Total contribution profit is INR {kpis['contribution_profit']:,.0f} "
        f"({kpis['margin_realized_pct']:.1f}% margin on realized revenue)."
    )

    for dim, label in (("Campaign", "campaign"), ("Category", "category"), ("Product", "product"), ("Sales_Channel", "sales channel")):
        summary = summarize_by_dimension(df, dim)
        if len(summary) >= 2:
            worst = summary.iloc[0]
            best = summary.iloc[-1]
            insights.append(
                f"By {label}, **{worst[dim]}** generates the lowest contribution profit "
                f"(INR {worst['Contribution_Profit_INR']:,.0f}, {worst['Profit_Margin_Pct']:.1f}% margin, "
                f"{worst['Avg_Discount_Pct']:.1f}% avg discount, {worst['Return_Rate_Pct']:.1f}% return rate), "
                f"whereas **{best[dim]}** leads at INR {best['Contribution_Profit_INR']:,.0f} "
                f"({best['Profit_Margin_Pct']:.1f}% margin)."
            )

    # Late delivery vs on-time comparison
    late_df = df[df["Is_Late"]]
    ontime_df = df[~df["Is_Late"]]
    if not late_df.empty and not ontime_df.empty:
        late_ret = late_df["Is_Returned"].mean() * 100.0
        ontime_ret = ontime_df["Is_Returned"].mean() * 100.0
        late_rat = late_df["Customer_Rating"].mean()
        ontime_rat = ontime_df["Customer_Rating"].mean()
        rating_note = ""
        if pd.notna(late_rat) and pd.notna(ontime_rat):
            rating_note = f" and lower average rating ({late_rat:.2f} vs {ontime_rat:.2f})"
        insights.append(
            f"Delivery SLA misses affect {kpis['late_delivery_rate_pct']:.1f}% of orders; "
            f"late orders show a {late_ret:.1f}% return rate vs {ontime_ret:.1f}% for on-time orders{rating_note}."
        )

    # Top return reason
    returned_df = df[df["Is_Returned"]]
    if not returned_df.empty:
        top_reason = returned_df["Return_Reason_Clean"].value_counts().index[0]
        top_reason_cnt = int(returned_df["Return_Reason_Clean"].value_counts().iloc[0])
        top_reason_share = top_reason_cnt / len(returned_df) * 100.0
        insights.append(
            f"Among {len(returned_df):,} returned orders, the leading return reason is "
            f"**{top_reason}** ({top_reason_cnt:,} orders, {top_reason_share:.1f}% of returns)."
        )

    return insights


def simulate_scenario(df: pd.DataFrame, inputs: ScenarioInputs) -> dict[str, float]:
    """Simulate a What-If scenario on the given DataFrame without double-counting.

    When all inputs are 0.0, this reproduces the exact baseline KPIs.
    """
    if df.empty:
        return compute_kpis(df)

    # 1. Discount adjustment (in percentage points, clamped to [0, 95]%)
    orig_disc = df["Discount_Pct"].to_numpy(dtype=float)
    new_disc = np.clip(orig_disc + inputs.discount_pp_delta, 0.0, 95.0)
    orig_factor = np.where(1.0 - orig_disc / 100.0 > 1e-9, 1.0 - orig_disc / 100.0, 1.0)
    new_factor = 1.0 - new_disc / 100.0
    if inputs.discount_pp_delta == 0.0:
        new_net_sales = df["Net_Sales_INR"].to_numpy(dtype=float)
    else:
        new_net_sales = df["Net_Sales_INR"].to_numpy(dtype=float) * (new_factor / orig_factor)

    # 2. Return rate adjustment (relative % change)
    is_ret = df["Is_Returned"].to_numpy(dtype=bool)
    ret_rel = inputs.return_rate_rel_pct / 100.0
    if ret_rel == 0.0:
        new_ret_weight = is_ret.astype(float)
    elif ret_rel < 0.0:
        keep_ret_prob = max(0.0, 1.0 + ret_rel)
        new_ret_weight = np.where(is_ret, keep_ret_prob, 0.0)
    else:
        base_ret_rate = float(is_ret.mean())
        non_ret_share = 1.0 - base_ret_rate
        add_prob = (
            min(1.0, (ret_rel * base_ret_rate) / non_ret_share)
            if non_ret_share > 1e-9
            else 0.0
        )
        new_ret_weight = np.where(is_ret, 1.0, add_prob)

    # 3. Cost adjustments
    new_cogs = df["COGS_INR"].to_numpy(dtype=float) * (1.0 + inputs.unit_cost_pct_delta / 100.0)
    new_delivery = df["Delivery_Cost_INR"].to_numpy(dtype=float) * (
        1.0 + inputs.delivery_cost_pct_delta / 100.0
    )

    ret_handling_orig = df["Return_Handling_Cost_INR"].to_numpy(dtype=float)
    avg_ret_handling = (
        float(ret_handling_orig[is_ret].mean()) if is_ret.any() else 0.0
    )
    base_ret_handling_per_order = np.where(is_ret, ret_handling_orig, avg_ret_handling)
    new_ret_handling = (
        new_ret_weight
        * base_ret_handling_per_order
        * (1.0 + inputs.return_handling_pct_delta / 100.0)
    )

    # 4. Volume multiplier
    vol_mult = max(0.0, 1.0 + inputs.order_volume_pct_delta / 100.0)

    # 5. Reconciled revenue and profit
    gross_sales = float(df["Gross_Sales_INR"].sum()) * vol_mult
    net_sales = float(new_net_sales.sum()) * vol_mult
    discount_amount = gross_sales - net_sales
    realized_revenue = float((new_net_sales * (1.0 - new_ret_weight)).sum()) * vol_mult
    refunded_sales = net_sales - realized_revenue
    cogs = float(new_cogs.sum()) * vol_mult
    delivery_cost = float(new_delivery.sum()) * vol_mult
    return_handling_cost = float(new_ret_handling.sum()) * vol_mult

    # Preserve exact reported baseline profit when all levers are 0
    if (
        inputs.discount_pp_delta == 0.0
        and inputs.return_rate_rel_pct == 0.0
        and inputs.delivery_cost_pct_delta == 0.0
        and inputs.unit_cost_pct_delta == 0.0
        and inputs.return_handling_pct_delta == 0.0
        and inputs.order_volume_pct_delta == 0.0
    ):
        contribution_profit = float(df["Contribution_Profit_INR"].sum())
    else:
        # Adjust by the exact delta from baseline reconciled profit so any sub-paisa
        # rounding in raw Contribution_Profit_INR stays consistent.
        baseline_reconciled = float(df["Reconciled_Profit_INR"].sum())
        baseline_reported = float(df["Contribution_Profit_INR"].sum())
        scenario_reconciled = realized_revenue - cogs - delivery_cost - return_handling_cost
        contribution_profit = scenario_reconciled + (baseline_reported - baseline_reconciled) * vol_mult

    margin_realized_pct = (
        (contribution_profit / realized_revenue * 100.0)
        if realized_revenue > 0
        else 0.0
    )
    margin_net_sales_pct = (
        (contribution_profit / net_sales * 100.0) if net_sales > 0 else 0.0
    )

    return {
        "orders": float(len(df)) * vol_mult,
        "units": float(df["Units"].sum()) * vol_mult,
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "avg_discount_pct": float(new_disc.mean()),
        "net_sales": net_sales,
        "refunded_sales": refunded_sales,
        "realized_revenue": realized_revenue,
        "cogs": cogs,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "contribution_profit": contribution_profit,
        "margin_realized_pct": margin_realized_pct,
        "margin_net_sales_pct": margin_net_sales_pct,
        "return_rate_pct": float(new_ret_weight.mean() * 100.0),
    }


def solve_goal_seek(
    df: pd.DataFrame,
    target_metric: str,
    target_value: float,
    bounds: dict[str, tuple[float, float]],
    order_volume_pct_delta: float = 0.0,
) -> GoalSeekResult:
    """Find minimal balanced lever adjustments within bounds to reach a profit/margin target.

    Distinguishes:
    - already_achieved: baseline already meets target
    - found: feasible intervention within bounds found via bisection
    - proven_unattainable: even the maximum-benefit corner within bounds cannot reach target
    - not_found: target may be reachable in principle, but search did not locate a solution
    """
    if df.empty:
        return GoalSeekResult(
            status="not_found",
            message="No data available in the current selection.",
            target_metric=target_metric,
            target_value=target_value,
            achieved_value=0.0,
            max_attainable_value=0.0,
            recommended_inputs=None,
            scenario_summary=None,
        )

    metric_key = (
        "contribution_profit" if target_metric == "profit" else "margin_realized_pct"
    )

    baseline = simulate_scenario(
        df, ScenarioInputs(order_volume_pct_delta=order_volume_pct_delta)
    )
    base_val = baseline[metric_key]
    if base_val >= target_value - 1e-6:
        return GoalSeekResult(
            status="already_achieved",
            message="The current baseline already meets or exceeds the specified target.",
            target_metric=target_metric,
            target_value=target_value,
            achieved_value=base_val,
            max_attainable_value=base_val,
            recommended_inputs=ScenarioInputs(order_volume_pct_delta=order_volume_pct_delta),
            scenario_summary=baseline,
        )

    # Most favorable corner (minimum discount, minimum returns, minimum costs)
    max_inputs = ScenarioInputs(
        discount_pp_delta=bounds.get("discount_pp_delta", (0.0, 0.0))[0],
        return_rate_rel_pct=bounds.get("return_rate_rel_pct", (0.0, 0.0))[0],
        delivery_cost_pct_delta=bounds.get("delivery_cost_pct_delta", (0.0, 0.0))[0],
        unit_cost_pct_delta=bounds.get("unit_cost_pct_delta", (0.0, 0.0))[0],
        return_handling_pct_delta=bounds.get("return_handling_pct_delta", (0.0, 0.0))[0],
        order_volume_pct_delta=order_volume_pct_delta,
    )
    max_summary = simulate_scenario(df, max_inputs)
    max_val = max_summary[metric_key]

    if max_val < target_value - 1e-6:
        return GoalSeekResult(
            status="proven_unattainable",
            message=(
                f"Target is proven unattainable within the selected intervention limits. "
                f"Maximum achievable value at full bounds is {max_val:,.2f}."
            ),
            target_metric=target_metric,
            target_value=target_value,
            achieved_value=max_val,
            max_attainable_value=max_val,
            recommended_inputs=max_inputs,
            scenario_summary=max_summary,
        )

    # Bisection along the ray t in [0, 1] from baseline (t=0) to max_inputs (t=1)
    def eval_at(t: float) -> tuple[ScenarioInputs, dict[str, float]]:
        inp = ScenarioInputs(
            discount_pp_delta=max_inputs.discount_pp_delta * t,
            return_rate_rel_pct=max_inputs.return_rate_rel_pct * t,
            delivery_cost_pct_delta=max_inputs.delivery_cost_pct_delta * t,
            unit_cost_pct_delta=max_inputs.unit_cost_pct_delta * t,
            return_handling_pct_delta=max_inputs.return_handling_pct_delta * t,
            order_volume_pct_delta=order_volume_pct_delta,
        )
        return inp, simulate_scenario(df, inp)

    lo, hi = 0.0, 1.0
    best_inp, best_sum = max_inputs, max_summary
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        inp_m, sum_m = eval_at(mid)
        if sum_m[metric_key] >= target_value:
            hi = mid
            best_inp, best_sum = inp_m, sum_m
        else:
            lo = mid

    if best_sum[metric_key] >= target_value - 1e-4:
        return GoalSeekResult(
            status="found",
            message="Feasible intervention mix found within the specified limits.",
            target_metric=target_metric,
            target_value=target_value,
            achieved_value=best_sum[metric_key],
            max_attainable_value=max_val,
            recommended_inputs=best_inp,
            scenario_summary=best_sum,
        )

    return GoalSeekResult(
        status="not_found",
        message="Search did not converge to a solution within the allowed iterations.",
        target_metric=target_metric,
        target_value=target_value,
        achieved_value=best_sum[metric_key],
        max_attainable_value=max_val,
        recommended_inputs=best_inp,
        scenario_summary=best_sum,
    )
