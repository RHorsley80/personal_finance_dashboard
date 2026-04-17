"""
checking.py - Checking account transaction parser and categorizer
Part of personal_finance_dashboard

Loads Chase checking account CSV exports, auto-categorizes transactions
by Type and Description keyword matching, and provides structured summaries
for the Cash Flow and Checking tabs.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Auto-categorization rules
# Each tuple: (regex pattern on Description, category label)
# Applied in order — first match wins.
# ---------------------------------------------------------------------------

DESCRIPTION_CATEGORY_RULES: list[tuple[str, str]] = [
    # Income
    (r"CHEVRON CORP.*REG SALARY",        "Paycheck"),
    (r"CHEVRON CORP",                    "Paycheck"),

    # Mortgage / solar (JPMORGAN CHASE ACH is the mortgage autopay)
    (r"JPMORGAN CHASE.*CHASE ACH",       "Mortgage"),
    (r"BluPeak CU.*ACCTFUNDPY",          "Solar Loan"),
    (r"BluPeak CU",                      "Solar Loan"),

    # Credit card autopay — these are pass-through, not expenses
    (r"CHASE CREDIT CRD AUTOPAY",        "Credit Card Payment"),
    (r"Payment to Chase card ending",    "Credit Card Payment"),

    # Auto lease
    (r"Auto Lease",                      "Auto Lease"),

    # Utilities
    (r"LADWP",                           "Electricity"),
    (r"SO CAL GAS|SoCalGas",             "Gas Utility"),
    (r"SPECTRUM",                        "Internet"),

    # Insurance
    (r"USAA P&C",                        "Insurance"),

    # Property tax
    (r"LA Co TTC",                       "Property Tax"),

    # Savings transfers
    (r"Online Transfer.*CFCU",           "Savings Transfer"),
    (r"ACCT_XFER",                       "Savings Transfer"),    # fallback on type

    # Zelle — inbound
    (r"Zelle payment from",              "Zelle Received"),

    # Zelle — outbound
    (r"Zelle payment to|QUICKPAY_DEBIT", "Zelle Sent"),

    # DMV
    (r"ST OF CA DMV",                    "DMV / Registration"),

    # Alarm
    (r"LA POLICEALARMEC",                "Alarm Service"),

    # Remodel / contractors
    (r"SUMMIT REMODELIN|REMODEL|PLUMBING|CONTRACTOR|CONSTRUCTION",
                                         "Home Improvement"),
    (r"Lane's Plumbing|Wurzel",          "Home Improvement"),

    # Tesla / EV
    (r"TESLA MOTORS",                    "EV / Auto"),

    # ATM
    (r"ATM WITHDRAWAL|NON-CHASE ATM",    "ATM Withdrawal"),

    # Fees
    (r"ATM FEE|NON-CHASE ATM FEE",       "Bank Fee"),

    # Checks
    (r"CHECK \d+",                       "Check Written"),

    # Debit card catch-all
    (r"TST\*|SP |CAFE|PIZZA|TACO|SUSHI|RESTO|DINING",
                                         "Food & Drink"),
]

# Type-level fallback categories (applied when no description rule matches)
TYPE_CATEGORY_FALLBACK: dict[str, str] = {
    "ACH_CREDIT":          "Other Income",
    "ACH_DEBIT":           "Recurring Autopay",
    "LOAN_PMT":            "Loan Payment",
    "BILLPAY":             "Bill Payment",
    "DEBIT_CARD":          "Debit Card Purchase",
    "CHECK_PAID":          "Check Written",
    "ACCT_XFER":           "Account Transfer",
    "CHASE_TO_PARTNERFI":  "Zelle Sent",
    "PARTNERFI_TO_CHASE":  "Zelle Received",
    "MISC_DEBIT":          "Miscellaneous Debit",
    "QUICKPAY_DEBIT":      "Zelle Sent",
    "ATM":                 "ATM Withdrawal",
    "FEE_TRANSACTION":     "Bank Fee",
}

# High-level grouping used for the cash flow view
FLOW_GROUP: dict[str, str] = {
    "Paycheck":            "Income",
    "Zelle Received":      "Income",
    "Other Income":        "Income",

    "Mortgage":            "Fixed Obligations",
    "Solar Loan":          "Fixed Obligations",
    "Auto Lease":          "Fixed Obligations",
    "Insurance":           "Fixed Obligations",
    "Internet":            "Fixed Obligations",
    "Electricity":         "Fixed Obligations",
    "Gas Utility":         "Fixed Obligations",
    "Property Tax":        "Fixed Obligations",
    "Alarm Service":       "Fixed Obligations",
    "DMV / Registration":  "Fixed Obligations",

    "Credit Card Payment": "Credit Card Payments",

    "Savings Transfer":    "Savings / Transfers",
    "Account Transfer":    "Savings / Transfers",

    "Zelle Sent":          "Discretionary",
    "ATM Withdrawal":      "Discretionary",
    "Debit Card Purchase": "Discretionary",
    "Food & Drink":        "Discretionary",
    "Home Improvement":    "Discretionary",
    "EV / Auto":           "Discretionary",
    "Check Written":       "Discretionary",

    "Recurring Autopay":   "Recurring Autopay",
    "Loan Payment":        "Loan Payment",
    "Bill Payment":        "Bill Payment",
    "Miscellaneous Debit": "Other Outflow",
    "Bank Fee":            "Other Outflow",
}


def _categorize(description: str, tx_type: str) -> str:
    """Return category for a single transaction."""
    for pattern, category in DESCRIPTION_CATEGORY_RULES:
        if re.search(pattern, description, re.IGNORECASE):
            return category
    return TYPE_CATEGORY_FALLBACK.get(tx_type, "Uncategorized")


def _flow_group(category: str) -> str:
    return FLOW_GROUP.get(category, "Other")


def _clean_description(desc: str) -> str:
    """Shorten noisy Chase descriptions to a readable form."""
    if not isinstance(desc, str):
        return desc
    # Strip PPD IDs, WEB IDs, transaction numbers
    desc = re.sub(r'\s+PPD ID:\s*\S+', '', desc)
    desc = re.sub(r'\s+WEB ID:\s*\S+', '', desc)
    desc = re.sub(r'ORIG CO NAME:', '', desc)
    desc = re.sub(r'CO ENTRY DESCR:\S+', '', desc)
    desc = re.sub(r'ORIG ID:\S+', '', desc)
    desc = re.sub(r'transaction #:\s*\S+', '', desc)
    desc = re.sub(r'Online Payment \d+', 'Online Payment', desc)
    desc = re.sub(r'Online Transfer \d+', 'Online Transfer', desc)
    desc = re.sub(r'\s{2,}', ' ', desc)
    # Shorten Zelle entries
    desc = re.sub(r'(Zelle payment (?:to|from) [^J]+)JPM\S+', r'\1', desc)
    desc = re.sub(r'(Zelle payment (?:to|from) [^B]+)BAC\S+', r'\1', desc)
    return desc.strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_checking_csv(path: str | Path) -> pd.DataFrame:
    """
    Load a single Chase checking account CSV.

    Columns returned:
        date, description, clean_description, amount, type,
        balance, category, flow_group, is_income, is_paycheck
    """
    df = pd.read_csv(str(path), index_col=False)
    df.columns = [c.strip() for c in df.columns]

    # Rename to consistent internal names
    df = df.rename(columns={
        "Posting Date":    "date",
        "Description":     "description",
        "Amount":          "amount",
        "Type":            "type",
        "Balance":         "balance",
        "Check or Slip #": "check_num",
    })

    df["date"]   = pd.to_datetime(df["date"])
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["balance"] = pd.to_numeric(df["balance"], errors="coerce")

    # Drop the Details column (just CREDIT/DEBIT, redundant with sign of amount)
    df = df.drop(columns=["Details", "check_num"], errors="ignore")

    # Categorize
    df["category"]   = df.apply(lambda r: _categorize(r["description"], r["type"]), axis=1)
    df["flow_group"] = df["category"].map(_flow_group).fillna("Other")
    df["clean_description"] = df["description"].apply(_clean_description)

    # Convenience flags
    df["is_income"]   = df["flow_group"] == "Income"
    df["is_paycheck"] = df["category"] == "Paycheck"

    return df.sort_values("date", ascending=False).reset_index(drop=True)


def load_all_checking(folder: str | Path) -> pd.DataFrame:
    """
    Load and combine all checking CSVs in folder (matched by '9692' in filename).
    Deduplicates on (date, description, amount).
    """
    folder = Path(folder)
    files = sorted(folder.glob("*9692*.CSV")) + sorted(folder.glob("*9692*.csv"))
    if not files:
        return pd.DataFrame()

    frames = [load_checking_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df = (
        df.drop_duplicates(subset=["date", "description", "amount"])
        .sort_values("date", ascending=False)
        .reset_index(drop=True)
    )
    return df


def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize transactions by month and flow_group.
    Returns a pivot: rows = year-month, columns = flow_group, values = net amount.
    """
    if df.empty:
        return pd.DataFrame()
    tmp = df.copy()
    tmp["month"] = tmp["date"].dt.to_period("M").astype(str)
    pivot = (
        tmp.groupby(["month", "flow_group"])["amount"]
        .sum()
        .unstack(fill_value=0)
        .sort_index()
    )
    return pivot


def recurring_obligations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify recurring fixed obligations — transactions appearing
    at least 2 months in the dataset with consistent amounts.
    Returns summary with description, category, avg amount, frequency.
    """
    fixed = df[df["flow_group"] == "Fixed Obligations"].copy()
    if fixed.empty:
        return pd.DataFrame()
    fixed["month"] = fixed["date"].dt.to_period("M")
    summary = (
        fixed.groupby("category")
        .agg(
            avg_amount=("amount", "mean"),
            months=("month", "nunique"),
            total=("amount", "sum"),
        )
        .reset_index()
    )
    summary["avg_amount"] = summary["avg_amount"].round(2)
    summary["total"] = summary["total"].round(2)
    return summary.sort_values("avg_amount")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    path = Path("/mnt/user-data/uploads/Chase9692_Activity_20260407.CSV")
    df = load_checking_csv(path)

    print(f"Loaded {len(df)} transactions")
    print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")

    print("\n--- Category breakdown ---")
    cat = df.groupby(["flow_group", "category"])["amount"].agg(["count", "sum"])
    print(cat.to_string())

    print("\n--- Monthly income vs outflow (last 6 months) ---")
    pivot = monthly_summary(df)
    key_cols = [c for c in ["Income", "Fixed Obligations", "Credit Card Payments",
                             "Savings / Transfers", "Discretionary"] if c in pivot.columns]
    print(pivot[key_cols].tail(6).to_string())

    print("\n--- Fixed monthly obligations ---")
    obs = recurring_obligations(df)
    for _, row in obs.iterrows():
        print(f"  {row['category']:<25} avg ${abs(row['avg_amount']):>8,.2f}/mo   "
              f"({row['months']} months)")

    print("\n--- Paycheck history ---")
    paychecks = df[df["is_paycheck"]].copy()
    print(paychecks[["date", "clean_description", "amount"]].head(10).to_string())

    print("\n--- Uncategorized transactions ---")
    uncat = df[df["category"] == "Uncategorized"]
    if len(uncat):
        print(uncat[["date", "description", "amount", "type"]].to_string())
    else:
        print("  None — all transactions categorized.")
