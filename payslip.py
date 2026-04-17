"""
payslip.py - Chevron pay stub PDF parser
Part of personal_finance_dashboard

Parses multi-page Chevron payslip PDFs (one stub per page) into structured
Payslip dataclasses. Handles mid-year ESIP cap shifts, bonus paychecks,
and benefit changes across plan years.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd
import pdfplumber


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_AMOUNT_RE = re.compile(r"-?\d{1,3}(?:,\d{3})*(?:\.\d{2})?")
_DATE_RE = re.compile(r"\d{2}/\d{2}/\d{4}")


def _parse_amount(text: str) -> float:
    """Extract first dollar amount from a string, return 0.0 if none found."""
    m = _AMOUNT_RE.search(text)
    return float(m.group().replace(",", "")) if m else 0.0


def _parse_all_amounts(text: str) -> list[float]:
    """Extract all dollar amounts from a string."""
    return [float(v.replace(",", "")) for v in _AMOUNT_RE.findall(text)]


def _parse_date(text: str) -> Optional[date]:
    """Extract first MM/DD/YYYY date from a string."""
    m = _DATE_RE.search(text)
    if m:
        parts = m.group().split("/")
        return date(int(parts[2]), int(parts[0]), int(parts[1]))
    return None


def _starts_with(line: str, *keywords: str) -> bool:
    """Case-insensitive prefix match against any keyword."""
    lower = line.lower()
    return any(lower.startswith(k.lower()) for k in keywords)


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------

@dataclass
class Payslip:
    """One parsed pay stub."""

    # --- Identity ---
    pay_period_begin: Optional[date] = None
    pay_period_end: Optional[date] = None
    check_date: Optional[date] = None

    # --- Top-line summary (Current period) ---
    gross_pay: float = 0.0
    pre_tax_deductions: float = 0.0
    post_tax_deductions: float = 0.0
    employee_taxes: float = 0.0
    net_pay: float = 0.0

    # --- Earnings breakdown ---
    salary: float = 0.0
    bonus_cip: float = 0.0          # CIP Active Employee (annual bonus)
    ra_points: float = 0.0          # R&A recognition points (taxable)
    imputed_income: float = 0.0     # Imputed life insurance income
    other_earnings: float = 0.0     # Holiday, vacation payouts, etc.

    # --- Pre-tax deductions ---
    esip_basic_pretax: float = 0.0   # 401k basic (2% match base)
    esip_supp_pretax: float = 0.0    # 401k supplemental
    dental_pretax: float = 0.0
    vision_pretax: float = 0.0
    fsa_pretax: float = 0.0          # Health FSA (appears Dec 2025+)
    other_pretax: float = 0.0        # Vol Grp Acc, Dental Surcharge, etc.

    # --- Post-tax deductions ---
    esip_basic_posttax: float = 0.0  # ESIP after pre-tax cap is hit
    insurance_posttax: float = 0.0   # Life, LTD, hospital, critical illness

    # --- Employee taxes ---
    federal_withholding: float = 0.0
    state_tax_ca: float = 0.0
    oasdi: float = 0.0
    medicare: float = 0.0
    ca_vdi: float = 0.0

    # --- Employer contributions ---
    esip_employer: float = 0.0       # Chevron 401k match

    # --- Derived / convenience ---
    esip_employee_total: float = 0.0  # pre-tax + post-tax ESIP combined
    total_tax_rate: float = 0.0       # employee_taxes / gross_pay
    effective_take_home_rate: float = 0.0  # net_pay / gross_pay

    # --- Absence balances ---
    vacation_available: float = 0.0

    def __post_init__(self):
        self.esip_employee_total = (
            self.esip_basic_pretax + self.esip_supp_pretax + self.esip_basic_posttax
        )
        if self.gross_pay > 0:
            self.total_tax_rate = self.employee_taxes / self.gross_pay
            self.effective_take_home_rate = self.net_pay / self.gross_pay

    @property
    def is_bonus_period(self) -> bool:
        return self.bonus_cip > 0

    @property
    def base_salary_annualized(self) -> float:
        """Annualize the per-period salary at 24 pay periods."""
        return self.salary * 24

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

# Section sentinel values
_SEC_NONE        = "none"
_SEC_EARNINGS    = "earnings"
_SEC_PRETAX      = "pretax"
_SEC_POSTTAX     = "posttax"
_SEC_EMP_TAXES   = "emp_taxes"
_SEC_EMPLOYER    = "employer"
_SEC_ABSENCE     = "absence"
_SEC_PAYMENT     = "payment"

# Lines that mark section transitions
_SEC_MARKERS = {
    "earnings":                        _SEC_EARNINGS,
    "pre tax deductions":              _SEC_PRETAX,
    "post tax deductions":             _SEC_POSTTAX,
    "employee taxes taxable base":     _SEC_EMP_TAXES,  # combined header line
    "employee taxes":                  _SEC_EMP_TAXES,
    "employer paid benefits":          _SEC_EMPLOYER,
    "absence balances":                _SEC_ABSENCE,
    "payment information":             _SEC_PAYMENT,
}

# Lines to skip entirely
_SKIP_PATTERNS = [
    "chevron usa inc",
    "name company",
    "hours worked",
    "description dates",
    "description amount",
    "description accrued",
    "bank account name",
    "jpmorgan chase",
    "non-negotiable",
    "(cid:",
]


def _should_skip(line: str) -> bool:
    lower = line.lower()
    return any(p in lower for p in _SKIP_PATTERNS)


def _detect_section(line: str) -> Optional[str]:
    """Return new section name if line is a section header, else None."""
    lower = line.lower().strip()
    for marker, sec in _SEC_MARKERS.items():
        if lower.startswith(marker):
            return sec
    return None


def _parse_page(text: str) -> Payslip:
    """Parse one page of text into a Payslip."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    p = Payslip()
    section = _SEC_NONE

    # Track which post-tax insurance items we've seen
    insurance_posttax_total = 0.0

    for line in lines:
        # --- Header row: dates — checked BEFORE skip so "Chevron USA Inc" in
        #     the employee detail line doesn't cause it to be dropped ---
        if re.search(r"\d{2}/\d{2}/\d{4}.*\d{2}/\d{2}/\d{4}.*\d{2}/\d{2}/\d{4}", line):
            dates = _DATE_RE.findall(line)
            if len(dates) >= 3:
                p.pay_period_begin = _parse_date(dates[0])
                p.pay_period_end   = _parse_date(dates[1])
                p.check_date       = _parse_date(dates[2])
            continue

        if _should_skip(line):
            continue

        # --- Summary row: Current gross/deductions/taxes/net ---
        if line.startswith("Current ") and section == _SEC_NONE:
            amounts = _parse_all_amounts(line)
            if len(amounts) >= 5:
                p.gross_pay            = amounts[0]
                p.pre_tax_deductions   = amounts[1]
                p.post_tax_deductions  = amounts[2]
                p.employee_taxes       = amounts[3]
                p.net_pay              = amounts[4]
            continue

        # --- Section transition ---
        new_sec = _detect_section(line)
        if new_sec:
            # "Pre Tax Deductions  Post Tax Deductions" is a combined header —
            # treat as entering pre-tax section
            if new_sec == _SEC_PRETAX:
                section = _SEC_PRETAX
            elif new_sec == _SEC_POSTTAX and "pre tax" not in line.lower():
                section = _SEC_POSTTAX
            elif new_sec not in (_SEC_PRETAX, _SEC_POSTTAX):
                section = new_sec
            continue

        # --- Totals / summary lines — skip ---
        if _starts_with(line, "Pre Tax Deductions ", "Post Tax Deductions ",
                         "Employee Taxes ", "Employer Paid Benefits ",
                         "YTD "):
            continue

        # ================================================================
        # EARNINGS
        # ================================================================
        if section == _SEC_EARNINGS:
            amounts = _parse_all_amounts(line)
            if not amounts:
                continue
            amt = amounts[-1]  # last number on line is always the amount

            if _starts_with(line, "Salary"):
                p.salary = amt
            elif _starts_with(line, "CIP Active Employee"):
                p.bonus_cip = amt
            elif _starts_with(line, "R&A PP"):
                p.ra_points += amt
            elif _starts_with(line, "Imp Inc"):
                p.imputed_income += amt
            else:
                # Holiday, vacation payout hours — no dollar amount to capture
                # (hours only, not cash — skip)
                pass

        # ================================================================
        # PRE-TAX DEDUCTIONS
        # Two-column layout: left col = pre-tax, right col = post-tax
        # Lines contain: Description  Amount  YTD  Description  Amount  YTD
        # ================================================================
        elif section == _SEC_PRETAX:
            amounts = _parse_all_amounts(line)
            if not amounts:
                continue
            lower = line.lower()

            # ESIP Basic Before Tax
            if "esip basic before tax" in lower:
                # When cap is hit, only YTD appears (one large number)
                # Guard: if amount >> period pre-tax total, it's YTD — skip
                if amounts[0] <= p.pre_tax_deductions + 1:
                    p.esip_basic_pretax = amounts[0]

            # ESIP Supp Before Tax
            elif "esip supp before tax" in lower:
                if amounts[0] <= p.pre_tax_deductions + 1:
                    p.esip_supp_pretax = amounts[0]

            # Dental (including surcharge)
            elif "dental" in lower and "after" not in lower:
                p.dental_pretax += amounts[0]

            # Vision
            elif "vision pre-tax" in lower:
                p.vision_pretax = amounts[0]

            # FSA
            elif "fsa" in lower:
                p.fsa_pretax = amounts[0]

            # Other pre-tax (Vol Grp Acc, etc.)
            elif any(k in lower for k in ["vol grp", "vol grp acc"]):
                p.other_pretax += amounts[0]

            # Right-column post-tax items embedded in same line
            # Pattern: "ESIP Basic Before Tax  X  YTD  Critical Ill Ins AfterTax  X  YTD"
            # We detect post-tax keywords anywhere in the line
            if "critical ill" in lower or "dep life" in lower or \
               "hospital indemnity" in lower or "ltd after" in lower or \
               "supp life after" in lower:
                # Find the post-tax amount — it follows the right-column description
                # The right column always has exactly 2 numbers (current, YTD)
                # Strategy: split on known post-tax keywords and take first amount after
                for keyword, idx in [
                    ("critical ill ins aftertax", 0),
                    ("dep life sp/dp after tax", 0),
                    ("hospital indemnity aft tx", 0),
                    ("ltd after tax", 0),
                    ("supp life after tax", 0),
                ]:
                    if keyword in lower:
                        # Find position of keyword and grab next amount
                        pos = lower.find(keyword)
                        rest = line[pos + len(keyword):]
                        rest_amounts = _parse_all_amounts(rest)
                        if rest_amounts:
                            insurance_posttax_total += rest_amounts[0]

            # ESIP Basic After Tax (post-cap shift)
            if "esip basic after tax" in lower:
                pos = lower.find("esip basic after tax")
                rest = line[pos + len("esip basic after tax"):]
                rest_amounts = _parse_all_amounts(rest)
                if rest_amounts:
                    p.esip_basic_posttax = rest_amounts[0]

        # ================================================================
        # EMPLOYEE TAXES
        # ================================================================
        elif section == _SEC_EMP_TAXES:
            amounts = _parse_all_amounts(line)
            if not amounts:
                continue
            lower = line.lower()

            if _starts_with(line, "OASDI ") and not _starts_with(line, "OASDI - Taxable"):
                p.oasdi = amounts[0]
            elif _starts_with(line, "Medicare ") and not _starts_with(line, "Medicare - Taxable"):
                p.medicare = amounts[0]
            elif _starts_with(line, "Federal Withholding ") and not _starts_with(line, "Federal Withholding - Taxable"):
                p.federal_withholding = amounts[0]
            elif _starts_with(line, "State Tax - CA") and not _starts_with(line, "State Tax Taxable"):
                p.state_tax_ca = amounts[0]
            elif _starts_with(line, "CA VDI"):
                p.ca_vdi = amounts[0]

        # ================================================================
        # EMPLOYER PAID BENEFITS
        # ================================================================
        elif section == _SEC_EMPLOYER:
            amounts = _parse_all_amounts(line)
            if not amounts:
                continue
            lower = line.lower()

            if "esip er contribution" in lower:
                p.esip_employer = amounts[0]

            # Absence balances appear in right column of this section
            if "vacation" in lower and "available" not in lower:
                # Line: "Vacation  6.67  0.00  166.01"
                # available is last amount
                if len(amounts) >= 3:
                    p.vacation_available = amounts[-1]

        # ================================================================
        # ABSENCE BALANCES (standalone section on some layouts)
        # ================================================================
        elif section == _SEC_ABSENCE:
            if _starts_with(line, "Vacation"):
                amounts = _parse_all_amounts(line)
                if len(amounts) >= 3:
                    p.vacation_available = amounts[-1]

    # Store accumulated insurance post-tax
    p.insurance_posttax = insurance_posttax_total

    # Recompute derived fields
    p.esip_employee_total = (
        p.esip_basic_pretax + p.esip_supp_pretax + p.esip_basic_posttax
    )
    if p.gross_pay > 0:
        p.total_tax_rate = p.employee_taxes / p.gross_pay
        p.effective_take_home_rate = p.net_pay / p.gross_pay

    return p


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_pdf(path: str | Path) -> list[Payslip]:
    """
    Parse a multi-page Chevron payslip PDF.
    Returns one Payslip per page, sorted by check_date ascending.
    """
    stubs = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text and "Pay Period Begin" in text:
                stub = _parse_page(text)
                if stub.check_date:
                    stubs.append(stub)

    stubs.sort(key=lambda s: s.check_date)
    return stubs


def to_dataframe(stubs: list[Payslip]) -> pd.DataFrame:
    """Convert a list of Payslip objects to a tidy DataFrame."""
    return pd.DataFrame([s.to_dict() for s in stubs])


# ---------------------------------------------------------------------------
# Validation — runs when executed directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    pdf_path = Path(r"data/payslips/CR_-_INT09133_-_Payslip_to_Print_04_08_2026.pdf")
    stubs = parse_pdf(pdf_path)
    df = to_dataframe(stubs)

    print(f"\nParsed {len(stubs)} pay stubs")
    print(f"Date range: {df['check_date'].min()} → {df['check_date'].max()}")

    print("\n--- Stub-by-stub summary ---")
    for s in stubs:
        bonus_flag = " ★ BONUS" if s.is_bonus_period else ""
        print(
            f"{s.check_date}  gross={s.gross_pay:>10,.2f}  "
            f"net={s.net_pay:>9,.2f}  "
            f"tax_rate={s.total_tax_rate:.1%}  "
            f"take_home={s.effective_take_home_rate:.1%}"
            f"{bonus_flag}"
        )

    print("\n--- Validation: spot-check stub 1 (01/07/2025) ---")
    s1 = stubs[0]
    print(f"  Gross pay:          ${s1.gross_pay:>10,.2f}  (expected  6,795.83)")
    print(f"  Net pay:            ${s1.net_pay:>10,.2f}  (expected  3,240.25)")
    print(f"  Federal withhold:   ${s1.federal_withholding:>10,.2f}  (expected    953.06)")
    print(f"  ESIP pre-tax:       ${s1.esip_basic_pretax + s1.esip_supp_pretax:>10,.2f}  (expected  1,495.09)")
    print(f"  ESIP employer:      ${s1.esip_employer:>10,.2f}  (expected    543.68)")
    print(f"  Vacation avail:     {s1.vacation_available:>10.2f}  (expected     166.01)")

    print("\n--- Validation: spot-check bonus stub (03/07/2025) ---")
    bonus = [s for s in stubs if s.is_bonus_period][0]
    print(f"  Gross pay:          ${bonus.gross_pay:>10,.2f}  (expected 35,725.83)")
    print(f"  Bonus CIP:          ${bonus.bonus_cip:>10,.2f}  (expected 28,930.00)")
    print(f"  Net pay:            ${bonus.net_pay:>10,.2f}  (expected 15,755.77)")
    print(f"  Federal withhold:   ${bonus.federal_withholding:>10,.2f}  (expected  5,899.73)")
    print(f"  ESIP pre-tax:       ${bonus.esip_basic_pretax + bonus.esip_supp_pretax:>10,.2f}  (expected  7,859.69)")

    print("\n--- Validation: spot-check ESIP cap stub (07/07/2025) ---")
    cap_stub = [s for s in stubs if s.check_date == date(2025, 7, 7)][0]
    print(f"  ESIP pre-tax:       ${cap_stub.esip_basic_pretax + cap_stub.esip_supp_pretax:>10,.2f}  (expected      0.00 — cap hit)")
    print(f"  ESIP post-tax:      ${cap_stub.esip_basic_posttax:>10,.2f}  (expected    139.00)")
    print(f"  ESIP total:         ${cap_stub.esip_employee_total:>10,.2f}  (expected    139.00)")

    print("\n--- Annual totals (all stubs) ---")
    print(f"  Total gross pay:    ${df['gross_pay'].sum():>12,.2f}")
    print(f"  Total net pay:      ${df['net_pay'].sum():>12,.2f}")
    print(f"  Total federal tax:  ${df['federal_withholding'].sum():>12,.2f}")
    print(f"  Total state tax:    ${df['state_tax_ca'].sum():>12,.2f}")
    print(f"  Total OASDI:        ${df['oasdi'].sum():>12,.2f}")
    print(f"  Total Medicare:     ${df['medicare'].sum():>12,.2f}")
    print(f"  Total ESIP (ee):    ${df['esip_employee_total'].sum():>12,.2f}")
    print(f"  Total ESIP (er):    ${df['esip_employer'].sum():>12,.2f}")
    print(f"  Avg take-home rate: {df.loc[df['gross_pay']>0,'effective_take_home_rate'].mean():.1%}")
    print(f"  Avg tax rate:       {df.loc[df['gross_pay']>0,'total_tax_rate'].mean():.1%}")
