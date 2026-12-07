# E-Commerce Profitability Decision-Support Application

An interactive Streamlit web application for diagnosing e-commerce profitability drivers, running What-If scenario simulations, and goal-seeking operational/pricing targets.

## Features
- **Session-Scoped CSV Upload & Validation**: Accepts any compatible order CSV in memory (no disk writes, no cross-session caching, no external APIs).
- **Descriptive & Diagnostic Analytics**: Reconciles Gross Sales, Discounts, Net Sales, Refunded Returns, Realized Revenue, COGS, Delivery Costs, Return Handling Costs, and Contribution Profit across Campaigns, Categories, Products, Sales Channels, and Cities.
- **Dynamic Management Insights**: Automatically computes key findings from the uploaded and filtered dataset.
- **What-If & Goal-Seeking Simulator**: Models discount, return rate, delivery cost, unit cost, return handling, and volume changes without double-counting, and identifies feasible lever combinations or proven-unattainable targets.

## Local Setup & Execution
- **Tested Python version**: `3.14` (`.venv` created locally with Python `3.14.6`; compatible with Python `3.11+`).

```powershell
# Create virtual environment
python -m venv .venv

# Install dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run the Streamlit app
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Running Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Cloud Deployment (Streamlit Community Cloud)
1. Push `app.py`, `analytics.py`, `requirements.txt`, and `README.md` to GitHub (keep datasets excluded via `.gitignore`).
2. In Streamlit Community Cloud, select the repository, branch `main`, and main file `app.py`.
3. Users upload their CSV dataset directly through the browser UI.
