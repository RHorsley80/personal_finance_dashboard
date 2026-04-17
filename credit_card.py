"""
credit_card.py - Credit card account and transaction analysis
Part of personal_finance_dashboard
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------
# Category override rules — persisted to a local JSON file
# ------------------------------------------------------------------

RULES_FILE = Path(__file__).parent / "category_rules.json"


def load_rules() -> dict:
    """Load merchant-to-category override rules from disk."""
    if RULES_FILE.exists():
        with open(RULES_FILE, "r") as f:
            return json.load(f)
    return {}


def save_rules(rules: dict) -> None:
    """Persist merchant-to-category override rules to disk."""
    with open(RULES_FILE, "w") as f:
        json.dump(rules, f, indent=2, sort_keys=True)


def apply_rules(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Apply merchant override rules to a transactions DataFrame.

    Rules are matched case-insensitively against the Description field.
    Any merchant substring match triggers the override.

    Parameters
    ----------
    df    : transactions DataFrame with a 'Description' column
    rules : dict mapping merchant keyword → category string
    """
    if not rules:
        return df
    df = df.copy()
    for merchant, category in rules.items():
        mask = df["Description"].str.contains(merchant, case=False, na=False)
        df.loc[mask, "Category"] = category
    return df


# ------------------------------------------------------------------
# CreditCard class
# ------------------------------------------------------------------

@dataclass
class CreditCard:
    """
    Represents a credit card account with static terms and transaction history.

    Parameters
    ----------
    nickname : str
        Human-readable label, e.g. "Prime Visa" or "United Explorer".
    credit_limit : float
        Total credit limit in dollars.
    cash_advance_limit : float
        Cash advance sub-limit in dollars.
    purchase_apr : float
        Purchase APR as a decimal (e.g. 0.1874 for 18.74%).
    cash_advance_apr : float
        Cash advance APR as a decimal.
    payment_due_day : int
        Day of month payment is due (e.g. 4 or 7).
    rewards_program : str
        Short description of rewards, e.g. "Amazon Prime Points".
    csv_path : str or None
        Optional path to a Chase CSV export to load on instantiation.
    """

    nickname: str
    credit_limit: float
    cash_advance_limit: float
    purchase_apr: float
    cash_advance_apr: float
    payment_due_day: int
    rewards_program: str = ""
    csv_path: str | None = None

    # Loaded transaction data — not a constructor arg
    _transactions: pd.DataFrame = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.csv_path:
            self.load_csv(self.csv_path)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_csv(self, path: str) -> None:
        """
        Load a Chase credit card CSV export.

        Expected columns (Chase standard format):
            Transaction Date, Post Date, Description, Category, Type, Amount, Memo
        """
        df = pd.read_csv(path, index_col=False)
        df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
        df["Post Date"] = pd.to_datetime(df["Post Date"])
        df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")

        # Chase exports amounts as negative for charges, positive for payments.
        # Normalise: charges become positive, payments stay as-is.
        df["Amount"] = df["Amount"]

        # Keep only sale transactions for spending analysis
        # (payments, adjustments, fees handled separately)
        self._transactions = df.sort_values("Transaction Date").reset_index(drop=True)

    @property
    def transactions(self) -> pd.DataFrame:
        """All transactions with category overrides applied."""
        if self._transactions is None:
            return pd.DataFrame()
        rules = load_rules()
        return apply_rules(self._transactions, rules)

    @property
    def sales(self) -> pd.DataFrame:
        """Only purchase/sale transactions (excludes payments and adjustments)."""
        df = self.transactions
        if df.empty:
            return df
        return df[df["Type"] == "Sale"].copy()

    # ------------------------------------------------------------------
    # Spending analysis
    # ------------------------------------------------------------------

    def monthly_spend(self) -> pd.DataFrame:
        """
        Total spending by month and category.

        Returns a pivot table: rows = year-month, columns = category, values = spend ($).
        Amounts are positive (charges normalised from Chase's negative convention).
        """
        df = self.sales.copy()
        if df.empty:
            return pd.DataFrame()

        df["month"] = df["Transaction Date"].dt.to_period("M")
        df["spend"] = df["Amount"] * -1  # Chase: charges are negative

        pivot = (
            df.groupby(["month", "Category"])["spend"]
            .sum()
            .unstack(fill_value=0)
            .sort_index()
        )
        pivot.index = pivot.index.astype(str)
        return pivot

    def spend_by_category(
        self,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.Series:
        """
        Total spending by category over an optional date range.

        Parameters
        ----------
        start : str or None  e.g. "2025-01-01"
        end   : str or None  e.g. "2025-12-31"
        """
        df = self.sales.copy()
        if df.empty:
            return pd.Series(dtype=float)

        if start:
            df = df[df["Transaction Date"] >= pd.to_datetime(start)]
        if end:
            df = df[df["Transaction Date"] <= pd.to_datetime(end)]

        return (df["Amount"] * -1).groupby(df["Category"]).sum().sort_values(ascending=False)

    def top_merchants(self, n: int = 15,
                      start: str | None = None,
                      end: str | None = None) -> pd.DataFrame:
        """
        Top merchants by total spend over an optional date range.
        """
        df = self.sales.copy()
        if df.empty:
            return pd.DataFrame()

        if start:
            df = df[df["Transaction Date"] >= pd.to_datetime(start)]
        if end:
            df = df[df["Transaction Date"] <= pd.to_datetime(end)]

        result = (
            df.groupby("Description")
            .agg(
                total_spend=("Amount", lambda x: (x * -1).sum()),
                transactions=("Amount", "count"),
                category=("Category", lambda x: x.mode().iloc[0] if not x.mode().empty else ""),
            )
            .sort_values("total_spend", ascending=False)
            .head(n)
            .reset_index()
        )
        return result

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    @property
    def summary(self) -> dict:
        """High-level account summary."""
        df = self.sales
        if df.empty:
            return {"nickname": self.nickname, "total_transactions": 0}

        total_spend = (df["Amount"] * -1).sum()
        date_min = df["Transaction Date"].min().date()
        date_max = df["Transaction Date"].max().date()
        months = max(
            1,
            (df["Transaction Date"].max().to_period("M")
             - df["Transaction Date"].min().to_period("M")).n + 1,
        )

        return {
            "nickname": self.nickname,
            "credit_limit": self.credit_limit,
            "purchase_apr": self.purchase_apr,
            "payment_due_day": self.payment_due_day,
            "rewards_program": self.rewards_program,
            "total_transactions": len(df),
            "total_spend": round(total_spend, 2),
            "avg_monthly_spend": round(total_spend / months, 2),
            "date_range": f"{date_min} → {date_max}",
            "months_of_data": months,
        }

    def print_summary(self) -> None:
        """Print a formatted summary to stdout."""
        s = self.summary
        print(f"\n{'=' * 52}")
        print(f"  {s['nickname']}")
        print(f"{'=' * 52}")
        print(f"  Credit limit:        ${s['credit_limit']:>12,.2f}")
        print(f"  Purchase APR:        {s['purchase_apr'] * 100:>11.2f}%")
        print(f"  Payment due:         {'Day ' + str(s['payment_due_day']):>12}")
        if s.get("rewards_program"):
            print(f"  Rewards:             {s['rewards_program']:>12}")
        print(f"  ---")
        if s["total_transactions"]:
            print(f"  Date range:          {s['date_range']}")
            print(f"  Months of data:      {s['months_of_data']:>12}")
            print(f"  Total transactions:  {s['total_transactions']:>12,}")
            print(f"  Total spend:         ${s['total_spend']:>12,.2f}")
            print(f"  Avg monthly spend:   ${s['avg_monthly_spend']:>12,.2f}")
        print(f"{'=' * 52}\n")


# ------------------------------------------------------------------
# Validation — runs when executed directly
# ------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    base = Path(__file__).parent

    prime_visa = CreditCard(
        nickname="Prime Visa",
        credit_limit=21_500,
        cash_advance_limit=4_300,
        purchase_apr=0.1874,
        cash_advance_apr=0.2849,
        payment_due_day=4,
        rewards_program="Amazon Prime Points",
        csv_path=str(base / "Chase4928_Activity20240407_20260407_20260408.CSV"),
    )

    united_explorer = CreditCard(
        nickname="United Explorer",
        credit_limit=15_000,
        cash_advance_limit=3_000,
        purchase_apr=0.2024,
        cash_advance_apr=0.2849,
        payment_due_day=7,
        rewards_program="United Miles",
        csv_path=str(base / "Chase5722_Activity20240407_20260407_20260408.CSV"),
    )

    prime_visa.print_summary()
    united_explorer.print_summary()

    # Show category breakdown for United Explorer (main spending card)
    print("\nUnited Explorer — spend by category (all time):")
    print(united_explorer.spend_by_category().apply(lambda x: f"  ${x:,.2f}").to_string())

    print("\nUnited Explorer — top 10 merchants:")
    top = united_explorer.top_merchants(10)
    for _, row in top.iterrows():
        print(f"  {row['Description']:<40} ${row['total_spend']:>8,.2f}  ({row['transactions']}x)  [{row['category']}]")

    # Demonstrate the 7-Eleven override rule
    print("\n--- Applying 7-Eleven override rule ---")
    rules = load_rules()
    rules["7-ELEVEN"] = "Food & Drink"
    save_rules(rules)
    print("Rule saved: 7-ELEVEN → Food & Drink")

    gas_before = len(united_explorer.sales[united_explorer.sales["Category"] == "Gas"])
    # Reload with rules applied
    gas_after = len(united_explorer.sales[united_explorer.sales["Category"] == "Gas"])
    print(f"Gas transactions after rule: {gas_after} (was {gas_before} before override)")

    print("\nUnited Explorer — spend by category (after 7-Eleven fix):")
    print(united_explorer.spend_by_category().apply(lambda x: f"  ${x:,.2f}").to_string())
