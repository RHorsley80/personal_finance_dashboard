"""
cfcu.py - Chevron Federal Credit Union savings account parser
Part of personal_finance_dashboard

Loads CFCU CSV exports, categorizes transactions by memo keyword,
and provides balance history and inflow summaries.

CFCU CSV format:
    Transaction Number, Date, Description, Memo,
    Amount Debit, Amount Credit, Balance, check_number, Fees

Note: This is a joint account (Ryan + Patricia). Wife's contributions
($416/mo from BofA) and Ryan's transfers ($200/mo from Chase) are
tracked separately. Tax refunds are the primary event of interest.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Categorization
# ---------------------------------------------------------------------------

def _categorize(memo: str, desc: str) -> str:
    memo = str(memo).upper()
    desc = str(desc).upper()

    if "IRS TREAS" in memo or "TAX REF" in memo:
        return "Federal Tax Refund"
    if "FRANCHISE TAX" in memo or "CASTTAXRFD" in memo:
        return "CA State Tax Refund"
    if "ANNUAL PERCENTAGE YIELD" in memo:
        return "Interest"
    if "JPMORGAN CHASE" in memo or ("EXT TRNSFR" in memo and "JPMORGAN" in memo):
        return "Transfer from Chase"
    # Catch Chase transfers that only say "Ext Trnsfr" with no bank name
    if "EXT TRNSFR" in memo and "BANK OF AMERICA" not in memo:
        return "Transfer from Chase"
    if "BANK OF AMERICA" in memo or "PATRICIA" in memo or "P2P" in memo:
        return "Wife's Contribution"
    if "STUDENT LOAN" in memo or "NAVIENT" in memo or \
       "MOHELA" in memo or "DEPT OF ED" in memo:
        return "Student Loan Payment"
    if "WITHDRAWAL" in desc or "SHARE WITHDRAW" in desc:
        return "Withdrawal"
    if "DEBIT" in desc or "PURCHASE" in desc or "POS" in desc:
        return "Purchase / Withdrawal"
    return "Other"


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_cfcu_csv(path: str | Path) -> pd.DataFrame:
    """
    Load a single CFCU CSV export.

    Returns a tidy DataFrame with columns:
        date, description, memo, amount, balance,
        category, is_credit, is_tax_refund
    """
    df = pd.read_csv(str(path), index_col=False)
    df.columns = [c.strip() for c in df.columns]

    df["Date"] = pd.to_datetime(df["Date"])
    df["Amount Debit"]  = pd.to_numeric(df["Amount Debit"],  errors="coerce").fillna(0)
    df["Amount Credit"] = pd.to_numeric(df["Amount Credit"], errors="coerce").fillna(0)
    df["Balance"]       = pd.to_numeric(df["Balance"],       errors="coerce")

    # Unified signed amount: credits positive, debits negative
    df["amount"]  = df["Amount Credit"] - df["Amount Debit"]
    df["balance"] = df["Balance"]

    df = df.rename(columns={
        "Date":        "date",
        "Description": "description",
        "Memo":        "memo",
    })

    df["category"]     = df.apply(lambda r: _categorize(r["memo"], r["description"]), axis=1)
    df["is_credit"]    = df["amount"] > 0
    df["is_tax_refund"]= df["category"].isin(["Federal Tax Refund", "CA State Tax Refund"])

    cols = ["date", "description", "memo", "amount", "balance",
            "category", "is_credit", "is_tax_refund"]
    return df[cols].sort_values("date").reset_index(drop=True)


def load_all_cfcu(folder: str | Path) -> pd.DataFrame:
    """
    Load and combine all CFCU CSVs from a folder.
    Deduplicates on (date, amount, memo).
    """
    folder = Path(folder)
    files = (
        sorted(folder.glob("*.csv")) +
        sorted(folder.glob("*.CSV"))
    )
    # Also check parent for legacy single-file layout
    if not files:
        return pd.DataFrame()

    frames = [load_cfcu_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df = (
        df.drop_duplicates(subset=["date", "amount", "memo"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    return df


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def balance_history(df: pd.DataFrame) -> pd.DataFrame:
    """Return date + balance for plotting balance over time."""
    return df[["date", "balance"]].copy()


def monthly_inflows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Total inflows by month and category.
    Returns a pivot: rows = year-month, columns = category.
    """
    credits = df[df["amount"] > 0].copy()
    if credits.empty:
        return pd.DataFrame()
    credits["month"] = credits["date"].dt.to_period("M").astype(str)
    pivot = (
        credits.groupby(["month", "category"])["amount"]
        .sum()
        .unstack(fill_value=0)
        .sort_index()
    )
    return pivot


def tax_refund_history(df: pd.DataFrame) -> pd.DataFrame:
    """
    All tax refund transactions with year annotation.
    """
    refunds = df[df["is_tax_refund"]].copy()
    refunds["year"] = refunds["date"].dt.year
    return refunds[["date", "category", "amount", "year"]].reset_index(drop=True)


def annual_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Year-by-year summary: total inflows, tax refunds, contributions, interest.
    """
    df = df.copy()
    df["year"] = df["date"].dt.year
    rows = []
    for year, grp in df.groupby("year"):
        credits = grp[grp["amount"] > 0]
        rows.append({
            "year":              year,
            "total_inflows":     credits["amount"].sum(),
            "federal_refund":    credits[credits["category"] == "Federal Tax Refund"]["amount"].sum(),
            "state_refund":      credits[credits["category"] == "CA State Tax Refund"]["amount"].sum(),
            "wife_contribution": credits[credits["category"] == "Wife's Contribution"]["amount"].sum(),
            "chase_transfer":    credits[credits["category"] == "Transfer from Chase"]["amount"].sum(),
            "interest":          credits[credits["category"] == "Interest"]["amount"].sum(),
            "ending_balance":    grp["balance"].iloc[-1],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    path = Path("/mnt/user-data/uploads/statement_Chevron_Federal_Credit_Union_0900_11_01_2024_to_04_09_2026.csv")
    df = load_cfcu_csv(path)

    print(f"Loaded {len(df)} transactions")
    print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"Current balance: ${df['balance'].iloc[-1]:,.2f}")

    print("\n--- Category breakdown ---")
    cat = df.groupby("category")["amount"].agg(["count", "sum"])
    cat.columns = ["count", "total"]
    for cat_name, row in cat.iterrows():
        print(f"  {cat_name:<30} {row['count']:>3} txns   ${row['total']:>10,.2f}")

    print("\n--- Annual summary ---")
    ann = annual_summary(df)
    for _, row in ann.iterrows():
        print(f"\n  {int(row['year'])}:")
        print(f"    Total inflows:      ${row['total_inflows']:>10,.2f}")
        print(f"    Federal refund:     ${row['federal_refund']:>10,.2f}")
        print(f"    CA state refund:    ${row['state_refund']:>10,.2f}")
        print(f"    Wife contribution:  ${row['wife_contribution']:>10,.2f}")
        print(f"    Chase transfer:     ${row['chase_transfer']:>10,.2f}")
        print(f"    Interest:           ${row['interest']:>10,.2f}")
        print(f"    Ending balance:     ${row['ending_balance']:>10,.2f}")

    print("\n--- Tax refund history ---")
    refunds = tax_refund_history(df)
    for _, row in refunds.iterrows():
        print(f"  {row['date'].date()}  {row['category']:<25}  ${row['amount']:>8,.2f}")
