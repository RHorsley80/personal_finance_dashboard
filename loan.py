"""
loan.py - Loan amortization and analysis
Part of personal_finance_dashboard
"""

from dataclasses import dataclass, field
from datetime import date
from dateutil.relativedelta import relativedelta
import pandas as pd


def _next_date(current: date, annual_payments: int, index: int) -> date:
    """Advance payment date based on payment frequency."""
    if annual_payments == 12:
        return current + relativedelta(months=1)
    elif annual_payments == 24:
        if current.day < 15:
            return current.replace(day=20)
        else:
            next_month = current + relativedelta(months=1)
            return next_month.replace(day=6)
    elif annual_payments == 26:
        return current + relativedelta(days=14)
    else:
        raise ValueError(f"annual_payments must be 12, 24, or 26. Got {annual_payments}.")


@dataclass
class Loan:
    """
    Represents an installment loan with optional extra payments.

    Parameters
    ----------
    name            : label for display
    principal       : loan balance at start_date (may be current remaining balance)
    apr             : annual percentage rate as decimal (e.g. 0.02375)
    term_years      : original loan term in years (used to compute base payment)
    start_date      : date of first payment (or next payment if using current balance)
    annual_payments : 12 monthly | 24 semi-monthly | 26 biweekly
    extra_payment   : additional principal per period
    lump_sums       : one-time extra principal keyed by period number
    discount_rate   : annualized opportunity cost rate for NPV/FV calculations
    """

    name:            str
    principal:       float
    apr:             float
    term_years:      int
    start_date:      date
    annual_payments: int   = 12
    extra_payment:   float = 0.0
    lump_sums:       dict  = field(default_factory=dict)
    discount_rate:   float = 0.08

    # ------------------------------------------------------------------
    # Core financial primitives
    # ------------------------------------------------------------------

    @property
    def periodic_rate(self) -> float:
        return self.apr / self.annual_payments

    @property
    def n_periods(self) -> int:
        return self.term_years * self.annual_payments

    @property
    def base_payment(self) -> float:
        """Standard PMT with no extra payments."""
        r = self.periodic_rate
        n = self.n_periods
        if r == 0:
            return self.principal / n
        return self.principal * r / (1 - (1 + r) ** -n)

    # ------------------------------------------------------------------
    # Amortization schedule
    # ------------------------------------------------------------------

    @property
    def schedule(self) -> pd.DataFrame:
        rows = []
        balance      = self.principal
        cum_interest = 0.0
        pmt          = self.base_payment
        r            = self.periodic_rate
        current_date = self.start_date
        period       = 1

        while balance > 0.0001 and period <= self.n_periods * 2:
            interest           = balance * r
            scheduled_principal = pmt - interest
            lump               = float(self.lump_sums.get(period, 0.0))
            extra              = self.extra_payment + lump
            principal_paid     = min(scheduled_principal + extra, balance)
            actual_payment     = principal_paid + interest
            extra_actual       = max(0.0, principal_paid - scheduled_principal)

            balance -= principal_paid
            if balance < 0.0001:
                balance = 0.0
            cum_interest += interest

            rows.append({
                "period":             period,
                "date":               current_date,
                "balance":            round(balance, 2),
                "payment":            round(actual_payment, 2),
                "principal":          round(principal_paid, 2),
                "interest":           round(interest, 2),
                "extra":              round(extra_actual, 2),
                "cumulative_interest":round(cum_interest, 2),
                "pct_principal":      round(principal_paid / actual_payment, 6)
                                      if actual_payment else 0.0,
            })

            if balance == 0.0:
                break

            current_date = _next_date(current_date, self.annual_payments, period)
            period += 1

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Summary metrics
    # ------------------------------------------------------------------

    @property
    def summary(self) -> dict:
        df            = self.schedule
        payoff_date   = df["date"].iloc[-1]
        total_interest = df["interest"].sum()

        # Base case (no extras) for comparison
        base = Loan(
            name=self.name, principal=self.principal, apr=self.apr,
            term_years=self.term_years, start_date=self.start_date,
            annual_payments=self.annual_payments, extra_payment=0.0,
            lump_sums={}, discount_rate=self.discount_rate,
        )
        base_df        = base.schedule
        scheduled_payoff = base_df["date"].iloc[-1]
        periods_saved  = len(base_df) - len(df)
        interest_saved = round(base_df["interest"].sum() - total_interest, 2)

        # NPV of interest savings — avoided interest discounted to period 0
        periodic_discount = self.discount_rate / self.annual_payments
        base_interest     = dict(zip(base_df["period"], base_df["interest"]))
        scen_interest     = dict(zip(df["period"],      df["interest"]))
        npv_interest_saved = 0.0
        for p in set(base_interest) | set(scen_interest):
            avoided = base_interest.get(p, 0.0) - scen_interest.get(p, 0.0)
            if avoided > 0:
                npv_interest_saved += avoided / (1 + periodic_discount) ** (p - 1)

        # FV of extra payments if invested instead
        base_n_periods = len(base_df)
        fv_if_invested = 0.0
        for _, row in df.iterrows():
            if row["extra"] > 0:
                periods_remaining = base_n_periods - row["period"]
                fv_if_invested += row["extra"] * (1 + periodic_discount) ** periods_remaining

        return {
            "name":                  self.name,
            "principal":             self.principal,
            "apr":                   self.apr,
            "annual_payments":       self.annual_payments,
            "base_payment":          round(self.base_payment, 2),
            "payoff_date":           payoff_date,
            "scheduled_payoff_date": scheduled_payoff,
            "periods_saved":         periods_saved,
            "total_interest":        round(total_interest, 2),
            "total_cost":            round(self.principal + total_interest, 2),
            "interest_saved":        interest_saved,
            "npv_interest_saved":    round(npv_interest_saved, 2),
            "fv_if_invested":        round(fv_if_invested, 2),
            "npv_extra_payments":    round(npv_interest_saved, 2),  # legacy alias
        }

    # ------------------------------------------------------------------
    # Display helper
    # ------------------------------------------------------------------

    def print_summary(self) -> None:
        s    = self.summary
        freq = {12: "Monthly", 24: "Semi-monthly", 26: "Biweekly"}[self.annual_payments]
        months_saved = s["periods_saved"] * 12 // self.annual_payments
        print(f"\n{'=' * 52}")
        print(f"  {s['name']}")
        print(f"{'=' * 52}")
        print(f"  Principal:      ${s['principal']:>12,.2f}")
        print(f"  APR:            {s['apr']*100:>11.3f}%")
        print(f"  Frequency:      {freq:>12}")
        print(f"  Base payment:   ${s['base_payment']:>12,.2f}")
        print(f"  Total interest: ${s['total_interest']:>12,.2f}")
        print(f"  Payoff date:    {s['payoff_date'].strftime('%b %Y'):>12}")
        if s["periods_saved"] > 0:
            print(f"  Interest saved: ${s['interest_saved']:>12,.2f}")
            print(f"  Time saved:     {months_saved//12}y {months_saved%12}m")
        print(f"{'=' * 52}\n")


# ------------------------------------------------------------------
# Module-level utility: solve for required extra payment
# ------------------------------------------------------------------

def solve_for_extra_payment(
    principal:          float,
    apr:                float,
    term_years:         int,
    start_date:         date,
    annual_payments:    int,
    target_payoff_date: date,
    discount_rate:      float = 0.08,
    max_iter:           int   = 100,
) -> float:
    """
    Binary search for the extra payment per period that achieves a
    target payoff date (to within ~one payment period).

    Returns 0.0 if the target is at or after the natural payoff date.
    """
    base = Loan(
        name="", principal=principal, apr=apr,
        term_years=term_years, start_date=start_date,
        annual_payments=annual_payments, extra_payment=0.0,
        discount_rate=discount_rate,
    )
    if target_payoff_date >= base.schedule["date"].iloc[-1]:
        return 0.0

    lo, hi = 0.0, float(principal)
    for _ in range(max_iter):
        mid    = (lo + hi) / 2
        trial  = Loan(
            name="", principal=principal, apr=apr,
            term_years=term_years, start_date=start_date,
            annual_payments=annual_payments, extra_payment=mid,
            discount_rate=discount_rate,
        )
        payoff = trial.schedule["date"].iloc[-1]
        if abs((payoff - target_payoff_date).days) <= 35:
            return round(mid, 2)
        if payoff > target_payoff_date:
            lo = mid
        else:
            hi = mid
    return round(mid, 2)


# ------------------------------------------------------------------
# Quick validation
# ------------------------------------------------------------------

if __name__ == "__main__":
    from datetime import date as d

    mortgage = Loan(
        name="Mortgage (Base)",
        principal=376750, apr=0.02375, term_years=20,
        start_date=d(2021, 4, 1), annual_payments=12,
        extra_payment=0.0, discount_rate=0.08,
    )
    mortgage.print_summary()
    row1 = mortgage.schedule.iloc[0]
    print(f"Period 1 — Payment: ${row1['payment']:.2f}  "
          f"Principal: ${row1['principal']:.2f}  "
          f"Interest: ${row1['interest']:.2f}")

    extra = solve_for_extra_payment(
        principal=376750, apr=0.02375, term_years=20,
        start_date=d(2021, 4, 1), annual_payments=12,
        target_payoff_date=d(2035, 1, 1),
    )
    print(f"\nExtra needed to pay off by Jan 2035: ${extra:,.2f}/mo")
    v = Loan(name="", principal=376750, apr=0.02375, term_years=20,
             start_date=d(2021, 4, 1), annual_payments=12, extra_payment=extra)
    print(f"Verified payoff: {v.schedule['date'].iloc[-1].strftime('%b %Y')}")
