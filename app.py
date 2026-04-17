"""
app.py - Personal Finance Dashboard
Loan amortization, spending, income & savings explorer
"""

from datetime import date, datetime
from pathlib import Path
from dateutil.relativedelta import relativedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cfcu import (annual_summary as cfcu_annual_summary, balance_history,
                  load_all_cfcu, monthly_inflows, tax_refund_history)
from checking import load_all_checking, monthly_summary, recurring_obligations
from credit_card import CreditCard, load_rules, save_rules
from loan import Loan, solve_for_extra_payment
from payslip import parse_pdf
from payslip import to_dataframe as payslip_to_df
from fred import fetch_fred, format_context_row

# ==================================================================
# Page config
# ==================================================================

st.set_page_config(
    page_title="Personal Finance Dashboard",
    page_icon="💰",
    layout="wide",
)

_APP_DIR = Path(__file__).parent

# ==================================================================
# Data store — one folder per account, no filename matching required
# ==================================================================

class DataStore:
    """
    Manages per-account data folders and provides helpers for
    last-updated timestamps and file upload.

    Folder layout (under data/ or data_test/):
        chase_checking/   Chase checking account CSVs
        chase_prime/      Chase Prime Visa (4928) CSVs
        chase_united/     Chase United Explorer (5722) CSVs
        cfcu/             CFCU savings account CSVs
        payslips/         Chevron payslip PDFs
    """

    FOLDERS = {
        "chase_checking": "Chase Checking",
        "chase_prime":    "Prime Visa",
        "chase_united":   "United Explorer",
        "cfcu":           "CFCU Savings",
        "payslips":       "Pay Stubs",
    }

    def __init__(self, base: Path):
        self.base = base

    def folder(self, key: str) -> Path:
        """Return the folder path. Does NOT create it — use ensure_folder() for writes."""
        return self.base / key

    def ensure_folder(self, key: str) -> Path:
        """Return the folder path, creating it if needed. Use for write operations only."""
        p = self.base / key
        p.mkdir(parents=True, exist_ok=True)
        return p

    def last_updated(self, key: str) -> str:
        """Return human-readable last-modified timestamp for the folder."""
        p = self.base / key
        if not p.exists():
            return "no data"
        files = [f for f in p.iterdir() if f.is_file()]
        if not files:
            return "empty"
        latest = max(f.stat().st_mtime for f in files)
        return datetime.fromtimestamp(latest).strftime("%b %d, %Y")

    def csv_files(self, key: str) -> list[Path]:
        p = self.base / key
        if not p.exists():
            return []
        return sorted(p.glob("*.csv")) + sorted(p.glob("*.CSV"))

    def pdf_files(self, key: str) -> list[Path]:
        p = self.base / key
        if not p.exists():
            return []
        return sorted(p.glob("*.pdf")) + sorted(p.glob("*.PDF"))

    def save_upload(self, key: str, uploaded_file) -> Path:
        """Save a Streamlit uploaded file to the account folder."""
        dest = self.ensure_folder(key) / uploaded_file.name
        with open(dest, "wb") as f:
            f.write(uploaded_file.getbuffer())
        return dest


# ==================================================================
# Sidebar
# ==================================================================

st.sidebar.header("Settings")

test_mode = st.sidebar.toggle("Test mode", value=True)
base_dir = _APP_DIR / ("data_test" if test_mode else "data")
ds = DataStore(base_dir)

st.sidebar.caption(f"📂 `{'data_test' if test_mode else 'data'}/`")

st.sidebar.divider()
st.sidebar.subheader("Data Sources")
for key, label in DataStore.FOLDERS.items():
    updated = ds.last_updated(key)
    icon = "🟢" if updated not in ("no data", "empty") else "⚪"
    st.sidebar.caption(f"{icon} **{label}** — {updated}")


# ==================================================================
# Import widget helper
# ==================================================================

def import_widget(key: str, label: str, accept: list[str],
                  instructions: str) -> bool:
    """
    Render a collapsed import expander for a data source.
    Returns True if a new file was just uploaded (triggers cache clear).
    """
    uploaded = False
    with st.expander(f"⬆️ Update {label}", expanded=False):
        st.caption(instructions)
        col1, col2 = st.columns([3, 1])
        with col1:
            f = st.file_uploader(
                f"Select {label} file",
                type=accept,
                key=f"upload_{key}",
                label_visibility="collapsed",
            )
        with col2:
            st.caption(f"Last updated:  \n**{ds.last_updated(key)}**")
        if f is not None:
            ds.save_upload(key, f)
            st.success(f"✅ Saved `{f.name}` to `{key}/`")
            st.cache_data.clear()
            uploaded = True
    return uploaded


# ==================================================================
# Cached loaders — keyed by folder path so cache busts on folder change
# ==================================================================

@st.cache_data(show_spinner=False)
def _load_checking(folder: str) -> pd.DataFrame:
    files = DataStore(Path(folder).parent).csv_files(Path(folder).name)
    if not files:
        return pd.DataFrame()
    from checking import load_checking_csv
    frames = [load_checking_csv(str(f)) for f in files]
    df = pd.concat(frames, ignore_index=True)
    return (df.drop_duplicates(subset=["date", "description", "amount"])
              .sort_values("date", ascending=False)
              .reset_index(drop=True))


@st.cache_data(show_spinner=False)
def _load_card(folder: str, nickname: str, credit_limit: float,
               cash_advance_limit: float, purchase_apr: float,
               cash_advance_apr: float, payment_due_day: int,
               rewards_program: str) -> tuple:
    files = DataStore(Path(folder).parent).csv_files(Path(folder).name)
    card = CreditCard(
        nickname=nickname,
        credit_limit=credit_limit,
        cash_advance_limit=cash_advance_limit,
        purchase_apr=purchase_apr,
        cash_advance_apr=cash_advance_apr,
        payment_due_day=payment_due_day,
        rewards_program=rewards_program,
    )
    if files:
        from credit_card import load_rules, apply_rules
        import pandas as pd
        frames = []
        for f in files:
            df = pd.read_csv(str(f), index_col=False)
            df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
            df["Post Date"] = pd.to_datetime(df["Post Date"])
            df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
            frames.append(df)
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["Transaction Date", "Description", "Amount"]
        ).sort_values("Transaction Date").reset_index(drop=True)
        card._transactions = combined
    return card, bool(files)


@st.cache_data(show_spinner=False)
def _load_payslips(folder: str) -> pd.DataFrame:
    """
    Load pay stub data. In test mode the folder contains a synthetic CSV
    (faster than PDF and contains no real personal data). In live mode
    it parses Chevron PDF(s) as before.
    """
    p = Path(folder)
    parent = p.parent
    key = p.name

    # CSV first (test mode synthetic data)
    csv_files = DataStore(parent).csv_files(key)
    if csv_files:
        frames = [pd.read_csv(str(f)) for f in csv_files]
        df = pd.concat(frames, ignore_index=True)
        df["check_date"] = pd.to_datetime(df["check_date"])
        return df.drop_duplicates(subset=["check_date"]).sort_values("check_date")

    # Fall back to PDFs (live mode)
    pdf_files = DataStore(parent).pdf_files(key)
    if not pdf_files:
        return pd.DataFrame(columns=["check_date"])
    frames = [payslip_to_df(parse_pdf(str(f))) for f in pdf_files]
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(subset=["check_date"]).sort_values("check_date")


@st.cache_data(show_spinner=False)
def _load_cfcu(folder: str, _file_count: int = 0) -> pd.DataFrame:
    return load_all_cfcu(folder)


# Card configs (static — won't change unless card is replaced)
CARD_CONFIGS = {
    "chase_prime": dict(
        nickname="Prime Visa",
        credit_limit=21_500, cash_advance_limit=4_300,
        purchase_apr=0.1874, cash_advance_apr=0.2849,
        payment_due_day=4, rewards_program="Amazon Prime Points",
    ),
    "chase_united": dict(
        nickname="United Explorer",
        credit_limit=15_000, cash_advance_limit=3_000,
        purchase_apr=0.2024, cash_advance_apr=0.2849,
        payment_due_day=7, rewards_program="United Miles",
    ),
}


# ==================================================================
# Tabs
# ==================================================================

tab_loans, tab_spending, tab_checking, tab_income, tab_savings, tab_cashflow = st.tabs([
    "🏦 Loans", "💳 Spending", "🏧 Checking", "💵 Income", "💰 Savings", "📊 Cash Flow"
])


# ==================================================================
# LOANS TAB
# ==================================================================

with tab_loans:

    st.sidebar.divider()
    st.sidebar.header("Loan Parameters")

    loan_choice = st.sidebar.selectbox("Select loan", ["Mortgage", "Solar Panels"])

    # Real defaults (live mode)
    DEFAULTS = {
        "Mortgage": dict(
            principal=376750.0, apr=2.375, term_years=20,
            start_date=date(2021, 4, 1), annual_payments=12,
        ),
        "Solar Panels": dict(
            principal=26583.79, apr=2.99, term_years=20,
            start_date=date(2023, 4, 1), annual_payments=12,
        ),
    }
    # Fictional defaults (test mode)
    DEFAULTS_TEST = {
        "Mortgage": dict(
            principal=450000.0, apr=3.750, term_years=30,
            start_date=date(2020, 6, 1), annual_payments=12,
        ),
        "Solar Panels": dict(
            principal=18000.0, apr=3.99, term_years=15,
            start_date=date(2022, 9, 1), annual_payments=12,
        ),
    }

    d = (DEFAULTS_TEST if test_mode else DEFAULTS)[loan_choice]

    # ------ Original loan parameters ------
    principal_orig = st.sidebar.number_input(
        "Original principal ($)", value=d["principal"], step=500.0, format="%.2f")
    apr = st.sidebar.number_input(
        "APR (%)", value=d["apr"], step=0.125, format="%.3f")
    term_years = st.sidebar.number_input(
        "Term (years)", value=d["term_years"], min_value=1, max_value=40, step=1)
    start_date_orig = st.sidebar.date_input(
        "First payment date", value=d["start_date"], key="loan_start_date")
    annual_payments = st.sidebar.selectbox(
        "Payment frequency", options=[12, 24, 26],
        format_func=lambda x: {12: "Monthly", 24: "Semi-monthly", 26: "Biweekly"}[x],
    )

    # ------ Current balance toggle ------
    st.sidebar.divider()
    use_current_balance = st.sidebar.toggle(
        "Use current balance", value=False,
        help="Switch from original loan to current remaining balance. "
             "Useful when you have made extra or irregular payments — "
             "enter your latest statement balance and next payment date.",
    )

    if use_current_balance:
        current_balance = st.sidebar.number_input(
            "Current remaining balance ($)",
            value=round(principal_orig * 0.85, 2),
            min_value=0.01, step=500.0, format="%.2f",
        )
        next_payment_date = st.sidebar.date_input(
            "Next payment date", value=date.today().replace(day=1),
            key="loan_next_payment",
        )
        # Working principal and start date for all calculations
        principal   = current_balance
        start_date  = next_payment_date
        mode_label  = "from current balance"
    else:
        principal   = principal_orig
        start_date  = start_date_orig
        mode_label  = "original terms"

    # ------ Opportunity cost (FRED-defaulted) ------
    st.sidebar.divider()
    st.sidebar.subheader("Opportunity Cost")

    # Try to get 10-yr Treasury from FRED for default
    @st.cache_data(show_spinner=False, ttl=3600)
    def _fetch_dgs10(api_key: str) -> float | None:
        try:
            import requests
            r = requests.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={"series_id": "DGS10", "api_key": api_key,
                        "file_type": "json", "sort_order": "desc", "limit": 2},
                timeout=6,
            )
            obs = [o for o in r.json()["observations"] if o["value"] != "."]
            return round(float(obs[0]["value"]), 2) if obs else None
        except Exception:
            return None

    try:
        from dotenv import load_dotenv
        import os
        load_dotenv()
        _fred_key = os.getenv("FRED_API_KEY", "41c56753ea072f84363d230c39e43095")
    except ImportError:
        _fred_key = "41c56753ea072f84363d230c39e43095"

    dgs10 = _fetch_dgs10(_fred_key)
    dr_default = dgs10 if dgs10 else 8.0

    use_fred_rate = st.sidebar.toggle(
        f"Use FRED 10-yr Treasury ({dgs10:.2f}% live)" if dgs10
        else "Use FRED 10-yr Treasury (unavailable)",
        value=(dgs10 is not None),
        disabled=(dgs10 is None),
        help="Pre-fills the discount rate with the current 10-year Treasury yield — "
             "the risk-free floor for opportunity cost. Adjust upward for equity-like returns.",
    )
    discount_rate_pct = st.sidebar.number_input(
        "Discount rate / opportunity cost (%)",
        value=dgs10 if (use_fred_rate and dgs10) else 8.0,
        step=0.25, format="%.2f",
    )
    discount_rate = discount_rate_pct / 100

    # ------ Scenario ------
    st.sidebar.divider()
    st.sidebar.subheader("Scenario")

    scenario_mode = st.sidebar.radio(
        "Define scenario by",
        options=["Extra payment per period", "Target payoff date"],
        index=0,
    )

    if scenario_mode == "Extra payment per period":
        extra_payment = st.sidebar.number_input(
            "Extra payment per period ($)",
            value=0.0, min_value=0.0, step=25.0, format="%.2f",
        )
        # Compute implied payoff date for display
        if extra_payment > 0:
            _scen_check = Loan(
                name="", principal=principal, apr=apr / 100,
                term_years=int(term_years), start_date=start_date,
                annual_payments=annual_payments, extra_payment=extra_payment,
                discount_rate=discount_rate,
            )
            st.sidebar.caption(
                f"Payoff: **{_scen_check.schedule['date'].iloc[-1].strftime('%b %Y')}**"
            )
        target_payoff = None
    else:
        # Target date mode — compute required extra payment
        _base_check = Loan(
            name="", principal=principal, apr=apr / 100,
            term_years=int(term_years), start_date=start_date,
            annual_payments=annual_payments, extra_payment=0.0,
            discount_rate=discount_rate,
        )
        natural_payoff = _base_check.schedule["date"].iloc[-1]

        target_payoff = st.sidebar.date_input(
            "Target payoff date",
            value=natural_payoff - relativedelta(years=3),
            min_value=start_date + relativedelta(months=6),
            max_value=natural_payoff,
            key="loan_target_payoff",
        )
        extra_payment = solve_for_extra_payment(
            principal=principal, apr=apr / 100,
            term_years=int(term_years), start_date=start_date,
            annual_payments=annual_payments,
            target_payoff_date=target_payoff,
            discount_rate=discount_rate,
        )
        freq_label = {12: "month", 24: "period", 26: "period"}[annual_payments]
        st.sidebar.metric(
            "Required extra payment",
            f"${extra_payment:,.2f}/{freq_label}",
        )

    # ------ Build loan objects ------
    base = Loan(
        name=f"{loan_choice} — Base",
        principal=principal, apr=apr / 100,
        term_years=int(term_years), start_date=start_date,
        annual_payments=annual_payments, extra_payment=0.0,
        discount_rate=discount_rate,
    )
    scenario = Loan(
        name=f"{loan_choice} — Scenario",
        principal=principal, apr=apr / 100,
        term_years=int(term_years), start_date=start_date,
        annual_payments=annual_payments, extra_payment=extra_payment,
        discount_rate=discount_rate,
    )

    base_s   = base.summary
    scen_s   = scenario.summary
    base_df  = base.schedule
    scen_df  = scenario.schedule
    has_scen = extra_payment > 0

    freq_label = {12: "month", 24: "period", 26: "period"}[annual_payments]
    months_saved = scen_s["periods_saved"] * 12 // annual_payments

    # ------ Mode banner ------
    if use_current_balance:
        st.info(
            f"📍 Showing projections from **current balance** "
            f"${principal:,.2f} as of {start_date.strftime('%b %d, %Y')}. "
            f"Original loan: ${principal_orig:,.2f} originated {start_date_orig.strftime('%b %Y')}."
        )

    # ------ Summary comparison table ------
    st.subheader(f"{loan_choice} — Summary")

    rows_table = [
        ("Base payment ($/period)",
         f"${base_s['base_payment']:,.2f}",
         f"${base_s['base_payment'] + extra_payment:,.2f}" if has_scen else "—"),
        ("Extra payment ($/period)",
         "—",
         f"${extra_payment:,.2f}" if has_scen else "—"),
        ("Total interest",
         f"${base_s['total_interest']:,.2f}",
         f"${scen_s['total_interest']:,.2f}" if has_scen else "—"),
        ("Interest saved",
         "—",
         f"${scen_s['interest_saved']:,.2f}" if has_scen else "—"),
        ("Total cost",
         f"${base_s['total_cost']:,.2f}",
         f"${scen_s['total_cost']:,.2f}" if has_scen else "—"),
        ("Payoff date",
         base_s["payoff_date"].strftime("%b %Y"),
         scen_s["payoff_date"].strftime("%b %Y") if has_scen else "—"),
        ("Time saved",
         "—",
         f"{months_saved // 12}y {months_saved % 12}m" if has_scen else "—"),
        ("NPV of interest saved",
         "—",
         f"${scen_s['npv_interest_saved']:,.2f}" if has_scen else "—"),
        ("FV if invested instead",
         "—",
         f"${scen_s['fv_if_invested']:,.2f}" if has_scen else "—"),
        ("Verdict",
         "—",
         ("💹 Investing wins by "
          f"${scen_s['fv_if_invested'] - scen_s['npv_interest_saved']:,.0f}")
         if has_scen and scen_s["fv_if_invested"] > scen_s["npv_interest_saved"]
         else ("🏠 Prepaying wins by "
               f"${scen_s['npv_interest_saved'] - scen_s['fv_if_invested']:,.0f}")
         if has_scen else "—"),
    ]

    summary_df = pd.DataFrame(rows_table, columns=["Metric", "Base Case", "Scenario"])
    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Metric":    st.column_config.TextColumn("Metric",    width="medium"),
            "Base Case": st.column_config.TextColumn("Base Case", width="small"),
            "Scenario":  st.column_config.TextColumn(
                "Scenario" if not has_scen
                else f"Scenario (+${extra_payment:,.0f}/{freq_label})",
                width="small",
            ),
        },
    )

    if not has_scen:
        st.caption(
            "Set an extra payment per period **or** a target payoff date "
            "in the sidebar to populate the Scenario column."
        )

    # Opportunity cost caption
    if has_scen:
        source = f"FRED 10-yr Treasury ({dgs10:.2f}%)" if (use_fred_rate and dgs10) \
                 else f"{discount_rate_pct:.2f}% (manual)"
        st.caption(
            f"Discount rate: **{discount_rate_pct:.2f}%** ({source}).  "
            f"NPV of interest saved = value of prepaying in today's dollars.  "
            f"FV if invested = those same payments compounded to the natural payoff date."
        )

    # ------ Charts ------
    st.divider()
    st.subheader("Remaining Balance Over Time")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=base_df["date"], y=base_df["balance"], name="Base case",
        line=dict(color="#636EFA", width=2),
        hovertemplate="%{x|%b %Y}<br>Balance: $%{y:,.0f}<extra></extra>",
    ))
    if has_scen:
        fig.add_trace(go.Scatter(
            x=scen_df["date"], y=scen_df["balance"],
            name=f"Scenario (+${extra_payment:,.0f}/{freq_label})",
            line=dict(color="#EF553B", width=2, dash="dash"),
            hovertemplate="%{x|%b %Y}<br>Balance: $%{y:,.0f}<extra></extra>",
        ))
    if use_current_balance:
        fig.add_vline(
            x=start_date.isoformat(), line_dash="dot", line_color="#f39c12",
        )
        fig.add_annotation(
            x=start_date.isoformat(),
            y=1, yref="paper",
            text="Current balance",
            showarrow=False,
            xanchor="left",
            font=dict(color="#f39c12", size=11),
            bgcolor="rgba(0,0,0,0.4)",
        )
    fig.update_layout(
        xaxis_title="Date", yaxis_title="Remaining Balance ($)",
        yaxis_tickformat="$,.0f", hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=30, b=10), height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cumulative Interest Paid Over Time")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=base_df["date"], y=base_df["cumulative_interest"], name="Base case",
        line=dict(color="#636EFA", width=2),
        hovertemplate="%{x|%b %Y}<br>Interest paid: $%{y:,.0f}<extra></extra>",
    ))
    if has_scen:
        fig2.add_trace(go.Scatter(
            x=scen_df["date"], y=scen_df["cumulative_interest"],
            name=f"Scenario (+${extra_payment:,.0f}/{freq_label})",
            line=dict(color="#EF553B", width=2, dash="dash"),
            hovertemplate="%{x|%b %Y}<br>Interest paid: $%{y:,.0f}<extra></extra>",
        ))
    fig2.update_layout(
        xaxis_title="Date", yaxis_title="Cumulative Interest ($)",
        yaxis_tickformat="$,.0f", hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=30, b=10), height=400,
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.divider()
    with st.expander("📋 Amortization Schedule", expanded=False):
        t1, t2 = st.tabs(["Base Case", "Scenario"])

        def format_schedule(df: pd.DataFrame) -> pd.DataFrame:
            out = df.copy()
            out["date"] = pd.to_datetime(out["date"]).dt.strftime("%b %Y")
            for col in ["balance", "payment", "principal", "interest",
                        "extra", "cumulative_interest"]:
                out[col] = out[col].apply(lambda x: f"${x:,.2f}")
            out["pct_principal"] = out["pct_principal"].apply(lambda x: f"{x:.1%}")
            out.columns = ["Period", "Date", "Balance", "Payment", "Principal",
                           "Interest", "Extra", "Cumul. Interest", "% Principal"]
            return out

        with t1:
            st.dataframe(format_schedule(base_df), use_container_width=True, hide_index=True)
        with t2:
            st.dataframe(format_schedule(scen_df), use_container_width=True, hide_index=True)


# ==================================================================
# SPENDING TAB
# ==================================================================

with tab_spending:

    import_widget(
        "chase_prime", "Prime Visa",
        accept=["csv", "CSV"],
        instructions="Export from chase.com → Account Activity → Download → CSV. "
                     "Any date range — duplicates are removed automatically.",
    )
    import_widget(
        "chase_united", "United Explorer",
        accept=["csv", "CSV"],
        instructions="Same as above for your United Explorer card.",
    )

    prime, prime_loaded = _load_card(str(ds.folder("chase_prime")), **CARD_CONFIGS["chase_prime"])
    united, united_loaded = _load_card(str(ds.folder("chase_united")), **CARD_CONFIGS["chase_united"])

    cards_available = {}
    if prime_loaded:
        cards_available["Prime Visa"] = prime
    if united_loaded:
        cards_available["United Explorer"] = united

    if not cards_available:
        st.warning(
            f"No credit card CSVs found in `{ds.folder('chase_prime').name}/` or "
            f"`{ds.folder('chase_united').name}/`. "
            "Use the import widgets above or enable Test mode."
        )
    else:
        st.subheader("Filters")
        fcol1, fcol2, fcol3 = st.columns(3)

        with fcol1:
            card_filter = st.selectbox("Card", ["All Cards"] + list(cards_available.keys()))

        if card_filter == "All Cards":
            all_sales = pd.concat(
                [c.sales.assign(card=name) for name, c in cards_available.items()],
                ignore_index=True,
            )
        else:
            all_sales = cards_available[card_filter].sales.copy()
            all_sales["card"] = card_filter

        all_sales["Transaction Date"] = pd.to_datetime(all_sales["Transaction Date"])

        with fcol2:
            min_date = all_sales["Transaction Date"].min().date()
            max_date = all_sales["Transaction Date"].max().date()
            date_range = st.date_input(
                "Date range", value=(min_date, max_date),
                min_value=min_date, max_value=max_date,
            )

        if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
            start_f, end_f = date_range
            filtered = all_sales[
                (all_sales["Transaction Date"].dt.date >= start_f) &
                (all_sales["Transaction Date"].dt.date <= end_f)
            ].copy()
        else:
            filtered = all_sales.copy()

        with fcol3:
            all_cats = sorted(filtered["Category"].dropna().unique().tolist())
            cat_filter = st.multiselect("Categories", all_cats, default=all_cats)

        if cat_filter:
            filtered = filtered[filtered["Category"].isin(cat_filter)]
        filtered["spend"] = filtered["Amount"] * -1

        if filtered.empty:
            st.info("No transactions match the current filters.")
        else:
            st.divider()
            st.subheader("Summary")
            total_spend    = filtered["spend"].sum()
            n_transactions = len(filtered)
            date_min = filtered["Transaction Date"].min()
            date_max = filtered["Transaction Date"].max()
            n_months = max(1, (date_max.to_period("M") - date_min.to_period("M")).n + 1)
            avg_monthly = total_spend / n_months

            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Total spend",       f"${total_spend:,.2f}")
            mc2.metric("Transactions",      f"{n_transactions:,}")
            mc3.metric("Avg monthly spend", f"${avg_monthly:,.2f}")
            mc4.metric("Months of data",    str(n_months))

            st.divider()
            chart_col1, chart_col2 = st.columns(2)

            # Shared color map so donut and bar use identical colors per category
            SPEND_COLORS = {
                "Food & Drink":        "#EF553B",
                "Shopping":            "#636EFA",
                "Bills & Utilities":   "#00CC96",
                "Travel":              "#AB63FA",
                "Home":                "#FFA15A",
                "Gas":                 "#19D3F3",
                "Groceries":           "#FF6692",
                "Health & Wellness":   "#B6E880",
                "Automotive":          "#FF97FF",
                "Entertainment":       "#FECB52",
                "Personal":            "#1CFFCE",
                "Education":           "#F9B6B6",
                "Gifts & Donations":   "#90D5FF",
                "Professional Services": "#C4B5FD",
                "Miscellaneous":       "#D3D3D3",
            }
            all_cats_sorted = sorted(filtered["Category"].dropna().unique().tolist())
            cat_colors = [SPEND_COLORS.get(c, "#AAAAAA") for c in all_cats_sorted]

            with chart_col1:
                st.subheader("Spend by Category")
                cat_totals = (filtered.groupby("Category")["spend"]
                              .sum().reindex(all_cats_sorted).dropna()
                              .sort_values(ascending=False))
                fig_donut = go.Figure(go.Pie(
                    labels=cat_totals.index, values=cat_totals.values,
                    hole=0.45, textinfo="label+percent",
                    marker_colors=[SPEND_COLORS.get(c, "#AAAAAA")
                                   for c in cat_totals.index],
                    hovertemplate="%{label}<br>$%{value:,.2f}<br>%{percent}<extra></extra>",
                ))
                fig_donut.update_layout(showlegend=False,
                                        margin=dict(l=10, r=10, t=10, b=10), height=380)
                st.plotly_chart(fig_donut, use_container_width=True)

            with chart_col2:
                st.subheader("Monthly Spend by Category")
                filtered["month"] = filtered["Transaction Date"].dt.to_period("M").astype(str)
                monthly = (filtered.groupby(["month", "Category"])["spend"]
                           .sum().reset_index())
                fig_bar = px.bar(
                    monthly, x="month", y="spend", color="Category",
                    color_discrete_map=SPEND_COLORS,
                    labels={"spend": "Spend ($)", "month": "Month"}, barmode="stack",
                )
                fig_bar.update_layout(
                    yaxis_tickformat="$,.0f", hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    margin=dict(l=10, r=10, t=30, b=10), height=380,
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            st.divider()
            st.subheader("Top Merchants")
            top_merchants = (
                filtered.groupby("Description")
                .agg(Total=("spend", "sum"), Transactions=("spend", "count"),
                     Category=("Category", lambda x: x.mode().iloc[0] if not x.mode().empty else ""))
                .sort_values("Total", ascending=False).head(20).reset_index()
            )
            top_merchants["Total"] = top_merchants["Total"].apply(lambda x: f"${x:,.2f}")
            top_merchants.columns = ["Merchant", "Total Spend", "# Transactions", "Category"]
            st.dataframe(top_merchants, use_container_width=True, hide_index=True)

            st.divider()
            with st.expander("⚙️ Category Override Rules", expanded=False):
                st.caption("Keywords matched case-insensitively. "
                           "Rules persist to `category_rules.json`.")
                rules = load_rules()
                if rules:
                    st.write("**Current rules:**")
                    st.dataframe(
                        pd.DataFrame([{"Keyword": k, "Category": v}
                                      for k, v in sorted(rules.items())]),
                        use_container_width=True, hide_index=True,
                    )
                else:
                    st.info("No override rules defined yet.")

                st.write("**Add a rule:**")
                r1, r2, r3 = st.columns([2, 2, 1])
                with r1:
                    new_merchant = st.text_input("Merchant keyword",
                                                 placeholder="e.g. 7-ELEVEN")
                with r2:
                    known_cats = sorted(set(
                        all_sales["Category"].dropna().unique().tolist() + [
                            "Food & Drink", "Gas", "Shopping", "Groceries",
                            "Bills & Utilities", "Travel", "Entertainment",
                            "Health & Wellness", "Automotive", "Home",
                            "Personal", "Miscellaneous", "Gifts & Donations", "Education",
                        ]
                    ))
                    new_category = st.selectbox("Override category", known_cats)
                with r3:
                    st.write("")
                    st.write("")
                    if st.button("Add rule"):
                        if new_merchant.strip():
                            rules[new_merchant.strip()] = new_category
                            save_rules(rules)
                            st.success(f"Saved: {new_merchant.strip()} → {new_category}")
                            st.cache_data.clear()
                            st.rerun()
                if rules:
                    st.write("**Remove a rule:**")
                    to_delete = st.selectbox("Select rule to remove",
                                             [""] + sorted(rules.keys()))
                    if st.button("Remove rule") and to_delete:
                        del rules[to_delete]
                        save_rules(rules)
                        st.success(f"Removed: {to_delete}")
                        st.cache_data.clear()
                        st.rerun()

            with st.expander("📋 Transactions", expanded=False):
                display = filtered[["Transaction Date", "Description",
                                    "Category", "spend", "card"]].copy()
                display["Transaction Date"] = display["Transaction Date"].dt.strftime("%b %d, %Y")
                display["spend"] = display["spend"].apply(lambda x: f"${x:,.2f}")
                display.columns = ["Date", "Description", "Category", "Amount", "Card"]
                st.dataframe(display.sort_values("Date", ascending=False),
                             use_container_width=True, hide_index=True)


# ==================================================================
# CHECKING TAB
# ==================================================================

with tab_checking:

    import_widget(
        "chase_checking", "Chase Checking",
        accept=["csv", "CSV"],
        instructions="Export from chase.com → Total Checking → Download Activity → CSV. "
                     "Suggested range: last 3 months. Duplicates handled automatically.",
    )

    chk = _load_checking(str(ds.folder("chase_checking")))

    if chk.empty:
        st.warning(
            f"No checking CSV found in `{ds.folder('chase_checking').name}/`. "
            "Use the import widget above or enable Test mode."
        )
    else:
        st.subheader("Filters")
        ccol1, ccol2 = st.columns(2)
        with ccol1:
            chk_min = chk["date"].min().date()
            chk_max = chk["date"].max().date()
            chk_range = st.date_input(
                "Date range", value=(chk_min, chk_max),
                min_value=chk_min, max_value=chk_max,
                key="chk_date_range",
            )
        with ccol2:
            flow_options = ["All"] + sorted(chk["flow_group"].unique().tolist())
            chk_flow = st.selectbox("Flow group", flow_options, key="chk_flow")

        if isinstance(chk_range, (list, tuple)) and len(chk_range) == 2:
            chk_filtered = chk[
                (chk["date"].dt.date >= chk_range[0]) &
                (chk["date"].dt.date <= chk_range[1])
            ].copy()
        else:
            chk_filtered = chk.copy()

        if chk_flow != "All":
            chk_filtered = chk_filtered[chk_filtered["flow_group"] == chk_flow]

        st.divider()
        st.subheader("Summary")
        income_total  = chk_filtered[chk_filtered["amount"] > 0]["amount"].sum()
        outflow_total = chk_filtered[chk_filtered["amount"] < 0]["amount"].sum()
        net_flow      = chk_filtered["amount"].sum()
        n_months_chk  = max(1, (
            chk_filtered["date"].max().to_period("M") -
            chk_filtered["date"].min().to_period("M")
        ).n + 1)

        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric("Total inflows",   f"${income_total:,.2f}")
        sm2.metric("Total outflows",  f"${abs(outflow_total):,.2f}")
        sm3.metric("Net flow",        f"${net_flow:,.2f}")
        sm4.metric("Avg monthly net", f"${net_flow / n_months_chk:,.2f}")

        st.divider()
        st.subheader("Monthly Cash Flow by Group")
        pivot = monthly_summary(chk_filtered)
        if not pivot.empty:
            col_order = ["Income", "Fixed Obligations", "Credit Card Payments",
                         "Savings / Transfers", "Discretionary",
                         "Recurring Autopay", "Loan Payment", "Bill Payment",
                         "Other Outflow", "Other"]
            plot_cols = [c for c in col_order if c in pivot.columns]
            plot_cols += [c for c in pivot.columns if c not in plot_cols]

            COLOR_MAP = {
                "Income":               "#2ecc71",
                "Fixed Obligations":    "#e74c3c",
                "Credit Card Payments": "#e67e22",
                "Savings / Transfers":  "#3498db",
                "Discretionary":        "#9b59b6",
                "Recurring Autopay":    "#c0392b",
                "Loan Payment":         "#e74c3c",
                "Bill Payment":         "#e67e22",
                "Other Outflow":        "#95a5a6",
                "Other":                "#bdc3c7",
            }
            fig_cf = go.Figure()
            for col in plot_cols:
                if col in pivot.columns:
                    fig_cf.add_trace(go.Bar(
                        x=pivot.index, y=pivot[col], name=col,
                        marker_color=COLOR_MAP.get(col, "#95a5a6"),
                        hovertemplate=f"{col}<br>%{{x}}<br>${{y:,.0f}}<extra></extra>",
                    ))
            fig_cf.update_layout(
                barmode="relative", xaxis_title="Month",
                yaxis_title="Amount ($)", yaxis_tickformat="$,.0f",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=10, r=10, t=30, b=10), height=420,
            )
            st.plotly_chart(fig_cf, use_container_width=True)

        st.divider()
        cols_obs = st.columns(2)
        with cols_obs[0]:
            st.subheader("Fixed Monthly Obligations")
            obs = recurring_obligations(chk_filtered)
            if not obs.empty:
                obs_display = obs.copy()
                obs_display["avg_amount"] = obs_display["avg_amount"].apply(
                    lambda x: f"${abs(x):,.2f}")
                obs_display["total"] = obs_display["total"].apply(
                    lambda x: f"${abs(x):,.2f}")
                obs_display.columns = ["Category", "Avg/Period", "Months Seen", "Total Paid"]
                st.dataframe(obs_display, use_container_width=True, hide_index=True)
                monthly_fixed = obs["avg_amount"].abs().sum()
                st.caption(f"Estimated monthly fixed burden: **${monthly_fixed:,.2f}**")

        with cols_obs[1]:
            st.subheader("Paycheck Deposits")
            paychecks = chk_filtered[chk_filtered["is_paycheck"]].copy()
            if not paychecks.empty:
                pay_display = paychecks[["date", "clean_description", "amount"]].copy()
                pay_display["date"] = pay_display["date"].dt.strftime("%b %d, %Y")
                pay_display["amount"] = pay_display["amount"].apply(lambda x: f"${x:,.2f}")
                pay_display.columns = ["Date", "Description", "Amount"]
                st.dataframe(pay_display.head(20), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Outflows by Category")
        outflows = chk_filtered[chk_filtered["amount"] < 0].copy()
        outflows["abs_amount"] = outflows["amount"].abs()
        if not outflows.empty:
            cat_totals = (outflows.groupby("category")["abs_amount"]
                          .sum().sort_values(ascending=False))
            fig_donut_chk = go.Figure(go.Pie(
                labels=cat_totals.index, values=cat_totals.values,
                hole=0.45, textinfo="label+percent",
                hovertemplate="%{label}<br>$%{value:,.2f}<br>%{percent}<extra></extra>",
            ))
            fig_donut_chk.update_layout(showlegend=False,
                                        margin=dict(l=10, r=10, t=10, b=10), height=400)
            st.plotly_chart(fig_donut_chk, use_container_width=True)

        with st.expander("📋 All Transactions", expanded=False):
            ledger = chk_filtered[["date", "clean_description", "amount",
                                    "category", "flow_group", "type"]].copy()
            ledger["date"] = ledger["date"].dt.strftime("%b %d, %Y")
            ledger["amount"] = ledger["amount"].apply(lambda x: f"${x:,.2f}")
            ledger.columns = ["Date", "Description", "Amount",
                              "Category", "Flow Group", "Type"]
            st.dataframe(ledger, use_container_width=True, hide_index=True)


# ==================================================================
# INCOME TAB
# ==================================================================

with tab_income:

    import_widget(
        "payslips", "Pay Stubs",
        accept=["pdf", "PDF"],
        instructions="Download your latest payslip PDF from the Chevron intranet "
                     "(Workday → Pay → Pay Slips). Each PDF may contain multiple pay periods.",
    )

    pay_df = _load_payslips(str(ds.folder("payslips")))

    if pay_df.empty or "gross_pay" not in pay_df.columns:
        st.info(
            f"📄 No pay stub PDF found in `{ds.folder('payslips').name}/`. "
            "Use the import widget above."
        )
    else:
        pay_df["year"]     = pay_df["check_date"].apply(lambda d: d.year)
        pay_df["month"]    = pay_df["check_date"].apply(lambda d: d.strftime("%Y-%m"))
        pay_df["is_bonus"] = pay_df["bonus_cip"] > 0
        pay_df["oasdi"]    = pay_df[["oasdi", "gross_pay"]].min(axis=1)

        years_available = sorted(pay_df["year"].unique(), reverse=True)
        selected_year = st.selectbox("Year", years_available, index=0, key="income_year")
        yr = pay_df[pay_df["year"] == selected_year].copy()

        st.divider()
        st.subheader(f"{selected_year} — Annual Summary")

        gross    = yr["gross_pay"].sum()
        net      = yr["net_pay"].sum()
        fed      = yr["federal_withholding"].sum()
        state    = yr["state_tax_ca"].sum()
        oasdi    = yr["oasdi"].sum()
        medicare = yr["medicare"].sum()
        ca_vdi   = yr["ca_vdi"].sum()
        total_tax = fed + state + oasdi + medicare + ca_vdi
        esip_ee  = yr["esip_employee_total"].sum()
        esip_er  = yr["esip_employer"].sum()

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Gross pay",             f"${gross:,.0f}")
        mc2.metric("Net take-home",         f"${net:,.0f}",
                   delta=f"{net/gross:.1%} of gross")
        mc3.metric("Total taxes",           f"${total_tax:,.0f}",
                   delta=f"{total_tax/gross:.1%} of gross", delta_color="inverse")
        mc4.metric("ESIP (your contribution)", f"${esip_ee:,.0f}",
                   delta=f"Chevron matched ${esip_er:,.0f}")

        st.divider()
        st.subheader("Where Does Your Gross Pay Go?")

        pre_tax_total  = yr["pre_tax_deductions"].sum()
        post_tax_total = yr["post_tax_deductions"].sum()
        tax_total      = yr["employee_taxes"].sum()

        fig_wf = go.Figure(go.Waterfall(
            orientation="v",
            measure=["absolute", "relative", "relative", "relative", "total"],
            x=["Gross Pay", "Taxes", "Pre-Tax Deductions",
               "Post-Tax Deductions", "Net Take-Home"],
            y=[gross, -tax_total, -pre_tax_total, -post_tax_total, net],
            text=[f"${abs(v):,.0f}" for v in
                  [gross, -tax_total, -pre_tax_total, -post_tax_total, net]],
            textposition="outside",
            connector=dict(line=dict(color="rgba(100,100,100,0.3)", width=1)),
            decreasing=dict(marker_color="#e74c3c"),
            increasing=dict(marker_color="#2ecc71"),
            totals=dict(marker_color="#27ae60"),
        ))
        fig_wf.update_layout(
            yaxis_title="Amount ($)", yaxis_tickformat="$,.0f",
            margin=dict(l=10, r=10, t=30, b=10), height=400, showlegend=False,
        )
        st.plotly_chart(fig_wf, use_container_width=True)

        tax_detail = {"Federal": fed, "CA State": state,
                      "OASDI": oasdi, "Medicare": medicare, "CA VDI": ca_vdi}
        tcols = st.columns(len(tax_detail))
        for col, (label, val) in zip(tcols, tax_detail.items()):
            col.metric(label, f"${val:,.0f}", f"{val/gross:.1%}")
        st.caption(
            "Pre-tax deductions include 401k (ESIP) and benefits premiums. "
            "Post-tax deductions include supplemental life, LTD, and other voluntary coverage."
        )

        st.divider()
        st.subheader("Paycheck History")

        # Sort by check_date so bonus appears in its correct chronological position
        yr_sorted = yr.sort_values("check_date").copy()
        yr_sorted["label"] = yr_sorted["check_date"].apply(lambda d: d.strftime("%b %d"))
        yr_sorted["color_gross"] = yr_sorted["is_bonus"].map(
            {True: "#f39c12", False: "#95a5a6"}
        )
        yr_sorted["color_net"] = yr_sorted["is_bonus"].map(
            {True: "#27ae60", False: "#2ecc71"}
        )

        fig_pay = go.Figure()

        # Gross bars — grey for regular, orange for bonus
        fig_pay.add_trace(go.Bar(
            x=yr_sorted["label"],
            y=yr_sorted["gross_pay"],
            name="Gross pay",
            marker_color=yr_sorted["color_gross"].tolist(),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Gross: $%{y:,.2f}<extra></extra>"
            ),
        ))

        # Net bars overlaid — darker green for bonus
        fig_pay.add_trace(go.Bar(
            x=yr_sorted["label"],
            y=yr_sorted["net_pay"],
            name="Net take-home",
            marker_color=yr_sorted["color_net"].tolist(),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Net: $%{y:,.2f}<extra></extra>"
            ),
        ))

        # Add bonus annotation
        for _, row in yr_sorted[yr_sorted["is_bonus"]].iterrows():
            fig_pay.add_annotation(
                x=row["label"],
                y=row["gross_pay"],
                text=f"★ Bonus: ${row['bonus_cip']:,.0f}",
                showarrow=True, arrowhead=2,
                arrowcolor="#f39c12",
                font=dict(color="#f39c12", size=11),
                ay=-40,
            )

        fig_pay.update_layout(
            barmode="overlay",
            xaxis_title="Check Date",
            yaxis_title="Amount ($)",
            yaxis_tickformat="$,.0f",
            xaxis=dict(type="category"),   # preserve insertion order (chronological)
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=10, r=10, t=30, b=10),
            height=380,
        )
        st.plotly_chart(fig_pay, use_container_width=True)

        st.divider()
        tcol1, tcol2 = st.columns(2)
        with tcol1:
            st.subheader("Tax Breakdown")
            fig_tax = go.Figure(go.Pie(
                labels=list(tax_detail.keys()),
                values=list(tax_detail.values()),
                hole=0.45, textinfo="label+percent",
                hovertemplate="%{label}<br>$%{value:,.2f}<br>%{percent}<extra></extra>",
                marker_colors=["#e74c3c", "#c0392b", "#e67e22", "#d35400", "#f39c12"],
            ))
            fig_tax.update_layout(showlegend=False,
                                  margin=dict(l=10, r=10, t=10, b=10), height=320)
            st.plotly_chart(fig_tax, use_container_width=True)
            st.caption(f"Total taxes: **${total_tax:,.0f}** ({total_tax/gross:.1%} of gross)")

        with tcol2:
            st.subheader("ESIP Contributions by Period")
            fig_esip = go.Figure()
            fig_esip.add_trace(go.Bar(
                x=yr["check_date"].apply(lambda d: d.strftime("%b %d")),
                y=yr["esip_basic_pretax"] + yr["esip_supp_pretax"],
                name="Pre-tax", marker_color="#3498db",
            ))
            fig_esip.add_trace(go.Bar(
                x=yr["check_date"].apply(lambda d: d.strftime("%b %d")),
                y=yr["esip_basic_posttax"],
                name="Post-tax (cap hit)", marker_color="#85c1e9",
            ))
            fig_esip.add_trace(go.Bar(
                x=yr["check_date"].apply(lambda d: d.strftime("%b %d")),
                y=yr["esip_employer"],
                name="Chevron match", marker_color="#27ae60",
            ))
            fig_esip.update_layout(
                barmode="stack", xaxis_title="Check Date",
                yaxis_title="Amount ($)", yaxis_tickformat="$,.0f",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=10, r=10, t=30, b=10), height=320,
            )
            st.plotly_chart(fig_esip, use_container_width=True)
            st.caption(f"Your total: **${esip_ee:,.0f}**  |  "
                       f"Chevron match: **${esip_er:,.0f}**  |  "
                       f"Combined: **${esip_ee + esip_er:,.0f}**")

        with st.expander("📋 Pay Stub Detail", expanded=False):
            stub_tbl = yr[[
                "check_date", "gross_pay", "salary", "bonus_cip",
                "federal_withholding", "state_tax_ca", "oasdi", "medicare",
                "esip_employee_total", "esip_employer", "net_pay",
                "effective_take_home_rate",
            ]].copy()
            stub_tbl["check_date"] = stub_tbl["check_date"].apply(
                lambda d: d.strftime("%b %d, %Y"))
            for col in ["gross_pay", "salary", "bonus_cip", "federal_withholding",
                        "state_tax_ca", "oasdi", "medicare",
                        "esip_employee_total", "esip_employer", "net_pay"]:
                stub_tbl[col] = stub_tbl[col].apply(lambda x: f"${x:,.2f}")
            stub_tbl["effective_take_home_rate"] = stub_tbl["effective_take_home_rate"].apply(
                lambda x: f"{x:.1%}")
            stub_tbl.columns = [
                "Check Date", "Gross", "Salary", "Bonus",
                "Federal", "CA State", "OASDI", "Medicare",
                "ESIP (yours)", "ESIP (Chevron)", "Net Pay", "Take-Home %",
            ]
            st.dataframe(stub_tbl, use_container_width=True, hide_index=True)


# ==================================================================
# SAVINGS TAB  (CFCU joint account)
# ==================================================================

with tab_savings:

    import_widget(
        "cfcu", "CFCU Savings",
        accept=["csv", "CSV"],
        instructions="Log in to chevronfcu.org → Account → Statements → Export CSV. "
                     "Choose a date range starting before your last export to avoid gaps.",
    )

    cfcu_df = _load_cfcu(str(ds.folder("cfcu")), _file_count=len(ds.csv_files("cfcu")))

    if cfcu_df.empty:
        st.info(
            f"No CFCU CSV found in `{ds.folder('cfcu').name}/`. "
            "Use the import widget above."
        )
    else:
        current_balance = cfcu_df["balance"].iloc[-1]
        date_min_cfcu   = cfcu_df["date"].min()
        date_max_cfcu   = cfcu_df["date"].max()
        total_inflows   = cfcu_df[cfcu_df["amount"] > 0]["amount"].sum()
        tax_refund_total = cfcu_df[cfcu_df["is_tax_refund"]]["amount"].sum()
        months_held = max(1, (date_max_cfcu.to_period("M") -
                              date_min_cfcu.to_period("M")).n + 1)

        st.subheader("CFCU Joint Savings Account")
        st.caption(
            "Joint account — contributions from both Ryan and Patricia. "
            "Tax refunds and loan repayments are the primary inflow events."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Current balance",   f"${current_balance:,.2f}")
        m2.metric("Total inflows",     f"${total_inflows:,.2f}")
        m3.metric("Tax refunds (all)", f"${tax_refund_total:,.2f}")
        m4.metric("Months of history", str(months_held))

        st.divider()
        st.subheader("Account Balance Over Time")
        bal = balance_history(cfcu_df)
        fig_bal = go.Figure()
        fig_bal.add_trace(go.Scatter(
            x=bal["date"], y=bal["balance"],
            mode="lines+markers",
            line=dict(color="#2ecc71", width=2),
            marker=dict(size=5),
            fill="tozeroy", fillcolor="rgba(46,204,113,0.1)",
            hovertemplate="%{x|%b %d, %Y}<br>Balance: $%{y:,.2f}<extra></extra>",
            name="Balance",
        ))
        refunds = cfcu_df[cfcu_df["is_tax_refund"]]
        for _, row in refunds.iterrows():
            fig_bal.add_annotation(
                x=row["date"], y=row["balance"],
                text=f"+${row['amount']:,.0f}",
                showarrow=True, arrowhead=2,
                arrowcolor="#f39c12",
                font=dict(color="#f39c12", size=11),
                ay=-35,
            )
        fig_bal.update_layout(
            xaxis_title="Date", yaxis_title="Balance ($)",
            yaxis_tickformat="$,.0f", hovermode="x unified",
            showlegend=False, margin=dict(l=10, r=10, t=30, b=10), height=380,
        )
        st.plotly_chart(fig_bal, use_container_width=True)

        st.divider()
        st.subheader("Annual Summary")
        ann = cfcu_annual_summary(cfcu_df)
        ann_display = ann.copy()
        for col in ["total_inflows", "federal_refund", "state_refund",
                    "wife_contribution", "chase_transfer", "interest", "ending_balance"]:
            ann_display[col] = ann_display[col].apply(lambda x: f"${x:,.2f}")
        ann_display["year"] = ann_display["year"].astype(int)
        ann_display.columns = ["Year", "Total Inflows", "Federal Refund",
                               "CA State Refund", "Patricia's Contribution",
                               "Chase Transfer", "Interest", "Ending Balance"]
        st.dataframe(ann_display, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Monthly Inflows by Category")
        mi = monthly_inflows(cfcu_df).reset_index()
        mi_melted = mi.melt(id_vars="month", var_name="Category", value_name="Amount")
        mi_melted = mi_melted[mi_melted["Amount"] > 0]
        CFCU_COLORS = {
            "Federal Tax Refund":  "#e74c3c",
            "CA State Tax Refund": "#e67e22",
            "Wife's Contribution": "#9b59b6",
            "Transfer from Chase": "#3498db",
            "Interest":            "#2ecc71",
        }
        fig_mi = px.bar(
            mi_melted, x="month", y="Amount", color="Category",
            color_discrete_map=CFCU_COLORS,
            labels={"Amount": "Amount ($)", "month": "Month"},
            barmode="stack",
        )
        fig_mi.update_layout(
            yaxis_tickformat="$,.0f", hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=10, r=10, t=30, b=10), height=350,
        )
        st.plotly_chart(fig_mi, use_container_width=True)

        st.divider()
        st.subheader("Tax Refund History")
        st.caption(
            "Federal and CA state refunds land in March each year. "
            "The 2026 federal refund ($9,037) was significantly larger than "
            "2025 ($4,465) — consistent with higher withholding on the salary "
            "increase and bonus year."
        )
        refund_df = tax_refund_history(cfcu_df)
        if not refund_df.empty:
            refund_display = refund_df.copy()
            refund_display["date"]   = refund_display["date"].dt.strftime("%b %d, %Y")
            refund_display["amount"] = refund_display["amount"].apply(lambda x: f"${x:,.2f}")
            refund_display.columns   = ["Date", "Type", "Amount", "Year"]
            st.dataframe(refund_display, use_container_width=True, hide_index=True)

            yoy = refund_df.groupby("year")["amount"].sum().reset_index()
            if len(yoy) >= 2:
                delta = yoy.iloc[-1]["amount"] - yoy.iloc[-2]["amount"]
                st.caption(
                    f"YoY change: **+${delta:,.0f}** "
                    f"({yoy.iloc[-2]['year']:.0f}: ${yoy.iloc[-2]['amount']:,.0f} → "
                    f"{yoy.iloc[-1]['year']:.0f}: ${yoy.iloc[-1]['amount']:,.0f})"
                )

        with st.expander("📋 All Transactions", expanded=False):
            ledger = cfcu_df[["date", "category", "amount", "balance", "memo"]].copy()
            ledger["date"]    = ledger["date"].dt.strftime("%b %d, %Y")
            ledger["amount"]  = ledger["amount"].apply(
                lambda x: f"+${x:,.2f}" if x >= 0 else f"-${abs(x):,.2f}")
            ledger["balance"] = ledger["balance"].apply(lambda x: f"${x:,.2f}")
            ledger["memo"]    = ledger["memo"].apply(
                lambda m: str(m).strip()[:60] if pd.notna(m) else "")
            ledger.columns = ["Date", "Category", "Amount", "Balance", "Memo"]
            st.dataframe(ledger, use_container_width=True, hide_index=True)


# ==================================================================
# CASH FLOW TAB
# ==================================================================

with tab_cashflow:

    # ----------------------------------------------------------
    # Gather data from other loaders — no new imports needed
    # ----------------------------------------------------------
    cf_pay  = _load_payslips(str(ds.folder("payslips")))
    cf_chk  = _load_checking(str(ds.folder("chase_checking")))
    cf_cfcu = _load_cfcu(str(ds.folder("cfcu")), _file_count=len(ds.csv_files("cfcu")))

    has_pay  = not cf_pay.empty and "gross_pay" in cf_pay.columns
    has_chk  = not cf_chk.empty
    has_cfcu = not cf_cfcu.empty

    if not has_pay and not has_chk:
        st.info("Cash Flow requires at least pay stub or checking data. "
                "Add files via the Income or Checking tabs.")
    else:
        # ----------------------------------------------------------
        # Year selector — based on available pay stub data
        # ----------------------------------------------------------
        if has_pay:
            cf_pay["year"]     = cf_pay["check_date"].apply(lambda d: d.year)
            cf_pay["oasdi"]    = cf_pay[["oasdi","gross_pay"]].min(axis=1)
            cf_pay["is_bonus"] = cf_pay["bonus_cip"] > 0
            cf_years = sorted(cf_pay["year"].unique(), reverse=True)
        else:
            cf_pay["year"] = pd.to_datetime(cf_chk["date"]).dt.year
            cf_years = sorted(cf_chk["date"].dt.year.unique(), reverse=True)

        cf_year = st.selectbox("Year", cf_years, index=0, key="cf_year")

        # ----------------------------------------------------------
        # Compute monthly averages for selected year
        # ----------------------------------------------------------

        # INCOME from pay stubs
        if has_pay:
            yr_pay = cf_pay[cf_pay["year"] == cf_year]
            n_stubs = len(yr_pay)
            # Use actual months covered, not 12, for partial years
            if n_stubs > 0:
                date_range_pay = (
                    yr_pay["check_date"].max() - yr_pay["check_date"].min()
                ).days / 30.44
                n_months_pay = max(1, round(date_range_pay)) if n_stubs > 1 else 1
            gross_monthly  = yr_pay["gross_pay"].sum() / max(n_stubs / 2, 1)
            net_monthly    = yr_pay["net_pay"].sum() / max(n_stubs / 2, 1)
            esip_ee_mo     = yr_pay["esip_employee_total"].sum() / max(n_stubs / 2, 1)
            esip_er_mo     = yr_pay["esip_employer"].sum() / max(n_stubs / 2, 1)
            taxes_monthly  = yr_pay["employee_taxes"].sum() / max(n_stubs / 2, 1)
        else:
            # Fall back to checking deposits
            yr_chk_income = cf_chk[
                (cf_chk["date"].dt.year == cf_year) & cf_chk["is_paycheck"]
            ]
            gross_monthly = net_monthly = yr_chk_income["amount"].sum() / 12
            esip_ee_mo = esip_er_mo = taxes_monthly = 0.0

        # OUTFLOWS from checking
        if has_chk:
            yr_chk = cf_chk[cf_chk["date"].dt.year == cf_year].copy()

            if yr_chk.empty:
                # No checking data for selected year — zero out all outflows
                fixed_mo = cc_mo = sav_mo = disc_mo = other_mo = 0.0
                mortgage_mo = solar_mo = insurance_mo = auto_mo = 0.0
                prop_tax_mo = electric_mo = internet_mo = gas_util_mo = 0.0
                st.info(
                    f"No checking data found for {cf_year}. "
                    "Outflow figures will show as $0 — select a year with checking data "
                    "or add a checking CSV covering this year."
                )
            else:
                fixed_df    = yr_chk[yr_chk["flow_group"] == "Fixed Obligations"]
                cc_df       = yr_chk[yr_chk["flow_group"] == "Credit Card Payments"]
                sav_df      = yr_chk[yr_chk["flow_group"] == "Savings / Transfers"]
                disc_df     = yr_chk[yr_chk["flow_group"] == "Discretionary"]
                other_df    = yr_chk[yr_chk["flow_group"].isin(
                    ["Recurring Autopay", "Bill Payment", "Other Outflow"]
                )]

                n_chk_months = max(1, (
                    yr_chk["date"].max().to_period("M") -
                    yr_chk["date"].min().to_period("M")
                ).n + 1)

                fixed_mo    = abs(fixed_df["amount"].sum())    / n_chk_months
                cc_mo       = abs(cc_df["amount"].sum())       / n_chk_months
                sav_mo      = abs(sav_df["amount"].sum())      / n_chk_months
                disc_mo     = abs(disc_df["amount"].sum())     / n_chk_months
                other_mo    = abs(other_df["amount"].sum())    / n_chk_months

                # Fixed sub-categories for ratio calcs
                def cat_avg(cat):
                    rows = fixed_df[fixed_df["category"] == cat]["amount"]
                    return abs(rows.sum()) / n_chk_months if not rows.empty else 0.0

                mortgage_mo   = cat_avg("Mortgage")
                solar_mo      = cat_avg("Solar Loan")
                insurance_mo  = cat_avg("Insurance")
                auto_mo       = cat_avg("Auto Lease")
                prop_tax_mo   = cat_avg("Property Tax")
                electric_mo   = cat_avg("Electricity")
                internet_mo   = cat_avg("Internet")
                gas_util_mo   = cat_avg("Gas Utility")
        else:
            fixed_mo = cc_mo = sav_mo = disc_mo = other_mo = 0.0
            mortgage_mo = solar_mo = insurance_mo = auto_mo = 0.0
            prop_tax_mo = electric_mo = internet_mo = gas_util_mo = 0.0

        # CFCU transfers
        cfcu_xfr_mo = 0.0
        if has_cfcu:
            cfcu_yr = cf_cfcu[cf_cfcu["date"].dt.year == cf_year]
            cfcu_xfr_mo = abs(
                cfcu_yr[cfcu_yr["category"] == "Transfer from Chase"]["amount"].sum()
            ) / max(1, cfcu_yr["date"].dt.month.nunique())
            cfcu_balance = cf_cfcu["balance"].iloc[-1]
        else:
            cfcu_balance = 0.0

        # ESIP = deliberate savings even though it comes off pre-tax
        total_deliberate_savings = esip_ee_mo + cfcu_xfr_mo
        total_outflow_mo = fixed_mo + cc_mo + sav_mo + disc_mo + other_mo
        surplus_mo = net_monthly - total_outflow_mo

        # ----------------------------------------------------------
        # KEY RATIOS
        # ----------------------------------------------------------
        savings_rate   = total_deliberate_savings / gross_monthly if gross_monthly else 0
        piti           = mortgage_mo + insurance_mo + prop_tax_mo
        housing_ratio  = piti / gross_monthly if gross_monthly else 0
        dti            = (mortgage_mo + solar_mo + auto_mo) / gross_monthly if gross_monthly else 0
        cfr            = net_monthly / fixed_mo if fixed_mo else 0
        efr            = cfcu_balance / fixed_mo if fixed_mo else 0
        fixed_pct      = fixed_mo / total_outflow_mo if total_outflow_mo else 0

        # Effective tax rate
        eff_tax_rate = taxes_monthly / gross_monthly if gross_monthly else 0

        # ----------------------------------------------------------
        # FRED Market Context
        # ----------------------------------------------------------
        # FRED API key — loaded from .env if present, otherwise uses default.
        # To use your own key: create a .env file in the project root with:
        #   FRED_API_KEY=your_key_here
        # The .env file is gitignored and never leaves your machine.
        try:
            from dotenv import load_dotenv
            import os
            load_dotenv()
            FRED_API_KEY = os.getenv("FRED_API_KEY", "41c56753ea072f84363d230c39e43095")
        except ImportError:
            FRED_API_KEY = "41c56753ea072f84363d230c39e43095"

        @st.cache_data(show_spinner=False, ttl=3600)   # cache 1 hour
        def _fetch_fred(api_key: str) -> dict:
            return fetch_fred(api_key)

        with st.spinner("Fetching market data..."):
            fred_data = _fetch_fred(FRED_API_KEY)

        fred_ok = not fred_data.get("_error") and any(
            fred_data.get(s) for s in ["MORTGAGE30US", "DGS10", "CPIAUCSL", "PSAVERT"]
        )

        # ----------------------------------------------------------
        # SECTION 1 — Market Context
        # ----------------------------------------------------------
        st.subheader("📡 Market Context")
        if fred_ok:
            ctx = format_context_row(
                fred_data,
                your_mortgage_rate=2.375,
                your_savings_rate=savings_rate * 100,
                cfcu_apy=0.10,
            )
            ctx_cols = st.columns(len(ctx))
            STATUS_COLOR = {"good": "🟢", "watch": "🟡", "neutral": "⚪"}
            for col, card in zip(ctx_cols, ctx):
                with col:
                    icon = STATUS_COLOR.get(card["status"], "⚪")
                    st.metric(
                        label=f"{icon} {card['label']}",
                        value=card["market"],
                        delta=card["delta"] if card["delta"] else None,
                    )
                    st.caption(f"{card['yours_label']}: **{card['yours']}**  \n"
                               f"_{card['note']}_")
            st.caption(f"Data from FRED (St. Louis Fed) — updated {fred_data.get('_fetched_at','')}")
        else:
            st.info("FRED data unavailable — check API key or network connection. "
                    f"Error: {fred_data.get('_error','unknown')}")

        # ----------------------------------------------------------
        # SECTION 2 — Personal Ratios (with lender benchmarks)
        # ----------------------------------------------------------
        st.divider()
        st.subheader("📐 Financial Ratios")
        st.caption("Benchmarks shown are lender guidelines or commonly accepted targets.")

        def ratio_status(value, good_threshold, warn_threshold, higher_is_better=True):
            if higher_is_better:
                return "🟢" if value >= good_threshold else "🟡" if value >= warn_threshold else "🔴"
            else:
                return "🟢" if value <= good_threshold else "🟡" if value <= warn_threshold else "🔴"

        r1, r2, r3, r4 = st.columns(4)

        with r1:
            icon = ratio_status(savings_rate, 0.20, 0.10, higher_is_better=True)
            st.metric(f"{icon} Savings Rate",
                      f"{savings_rate:.1%}",
                      delta="target: >20%")
            st.caption("ESIP contributions + CFCU transfers / gross pay")

        with r2:
            icon = ratio_status(housing_ratio, 0.28, 0.35, higher_is_better=False)
            st.metric(f"{icon} Housing Ratio (PITI)",
                      f"{housing_ratio:.1%}",
                      delta="lender max: 28%",
                      delta_color="off")
            st.caption("Mortgage + insurance + property tax / gross pay")

        with r3:
            icon = ratio_status(dti, 0.36, 0.43, higher_is_better=False)
            st.metric(f"{icon} Debt-to-Income (DTI)",
                      f"{dti:.1%}",
                      delta="lender max: 36%",
                      delta_color="off")
            st.caption("All debt payments / gross monthly income")

        with r4:
            icon = ratio_status(efr, 6, 3, higher_is_better=True)
            st.metric(f"{icon} Emergency Fund",
                      f"{efr:.1f}x months",
                      delta="target: 3-6 months")
            st.caption(f"CFCU balance ${cfcu_balance:,.0f} / monthly fixed ${fixed_mo:,.0f}")

        r5, r6, r7, r8 = st.columns(4)

        with r5:
            icon = ratio_status(cfr, 1.5, 1.0, higher_is_better=True)
            st.metric(f"{icon} Cash Flow Ratio",
                      f"{cfr:.2f}x",
                      delta="target: >1.5x")
            st.caption("Net income / fixed obligations")

        with r6:
            icon = ratio_status(fixed_pct, 0.70, 0.80, higher_is_better=False)
            st.metric(f"{icon} Fixed vs Variable",
                      f"{fixed_pct:.0%} fixed",
                      delta="lower = more flexibility",
                      delta_color="off")
            st.caption("Fixed obligations / total monthly outflow")

        with r7:
            icon = ratio_status(eff_tax_rate, 0.35, 0.42, higher_is_better=False)
            st.metric(f"{icon} Effective Tax Rate",
                      f"{eff_tax_rate:.1%}",
                      delta="FYI — no benchmark",
                      delta_color="off")
            st.caption("Total taxes withheld / gross pay")

        with r8:
            surplus_pct = surplus_mo / net_monthly if net_monthly else 0
            icon = "🟢" if surplus_mo > 500 else "🟡" if surplus_mo > 0 else "🔴"
            st.metric(f"{icon} Monthly Surplus",
                      f"${surplus_mo:,.0f}",
                      delta=f"{surplus_pct:.1%} of take-home")
            st.caption("Net pay minus all tracked outflows")

        # ----------------------------------------------------------
        # SECTION 3 — Monthly waterfall
        # ----------------------------------------------------------
        st.divider()
        st.subheader("💧 Monthly Cash Flow Waterfall")
        st.caption(f"Average monthly figures — {cf_year}")

        wf_labels = ["Net Income"]
        wf_values = [net_monthly]
        wf_measures = ["absolute"]

        # Build waterfall items — only outflows from net pay (post-tax)
        # ESIP is excluded: it is deducted from gross before net pay is calculated
        # and is already reflected in the Income tab waterfall.
        waterfall_items = [
            ("Mortgage",       -mortgage_mo),
            ("Insurance",      -insurance_mo),
            ("Property Tax",   -prop_tax_mo),
            ("Solar Loan",     -solar_mo),
            ("Auto Lease",     -auto_mo),
            ("Electricity",    -electric_mo),
            ("Internet",       -internet_mo),
            ("Gas Utility",    -gas_util_mo),
            ("Credit Cards",   -cc_mo),
            ("Savings (CFCU)", -sav_mo),
            ("Discretionary",  -(disc_mo + other_mo)),
        ]
        # Only include non-zero items
        waterfall_items = [(l, v) for l, v in waterfall_items if abs(v) > 1]

        for label, value in waterfall_items:
            wf_labels.append(label)
            wf_values.append(value)
            wf_measures.append("relative")

        wf_labels.append("Surplus")
        wf_values.append(surplus_mo)
        wf_measures.append("total")

        fig_wfall = go.Figure(go.Waterfall(
            orientation="v",
            measure=wf_measures,
            x=wf_labels,
            y=wf_values,
            text=[f"${abs(v):,.0f}" for v in wf_values],
            textposition="outside",
            connector=dict(line=dict(color="rgba(100,100,100,0.2)", width=1)),
            decreasing=dict(marker_color="#e74c3c"),
            increasing=dict(marker_color="#2ecc71"),
            totals=dict(marker_color="#27ae60" if surplus_mo >= 0 else "#e74c3c"),
        ))
        fig_wfall.update_layout(
            yaxis_title="Amount ($)",
            yaxis_tickformat="$,.0f",
            margin=dict(l=10, r=10, t=30, b=10),
            height=460,
            showlegend=False,
        )
        st.plotly_chart(fig_wfall, use_container_width=True)

        # ----------------------------------------------------------
        # SECTION 4 — Scenario: What if I add a new loan?
        # ----------------------------------------------------------
        st.divider()
        st.subheader("🔮 Remodel / New Loan Scenario")
        st.caption("See how a new fixed payment affects your key ratios.")

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            new_loan_payment = st.number_input(
                "New monthly payment ($)", value=0.0,
                min_value=0.0, step=50.0, format="%.0f",
                key="cf_new_payment",
            )
        with sc2:
            new_loan_label = st.text_input(
                "Label", value="Remodel Loan", key="cf_loan_label"
            )
        with sc3:
            st.write("")
            st.write("")
            st.caption("Adjust payment to see impact on ratios below")

        if new_loan_payment > 0:
            new_dti         = dti + (new_loan_payment / gross_monthly)
            new_cfr         = net_monthly / (fixed_mo + new_loan_payment)
            new_surplus     = surplus_mo - new_loan_payment
            new_fixed_pct   = (fixed_mo + new_loan_payment) / (total_outflow_mo + new_loan_payment)

            st.write(f"**Impact of adding ${new_loan_payment:,.0f}/mo for {new_loan_label}:**")

            sc_cols = st.columns(4)
            def delta_metric(col, label, before, after, fmt=".1%", higher_is_better=False):
                delta_val = after - before
                delta_str = f"{delta_val:+.1%}" if fmt == ".1%" else f"${delta_val:+,.0f}"
                col.metric(label, f"{after:{fmt}}" if fmt != "$" else f"${after:,.0f}",
                           delta=delta_str,
                           delta_color="inverse" if not higher_is_better else "normal")

            delta_metric(sc_cols[0], "New DTI",          dti,        new_dti,      ".1%", False)
            delta_metric(sc_cols[1], "New Cash Flow Ratio",
                         cfr, new_cfr, ".2f", True)
            sc_cols[1].metric("", "")  # spacing
            delta_metric(sc_cols[2], "New Fixed %",      fixed_pct,  new_fixed_pct, ".0%", False)
            sc_cols[3].metric(
                f"New Monthly Surplus",
                f"${new_surplus:,.0f}",
                delta=f"${new_surplus - surplus_mo:+,.0f}",
                delta_color="inverse",
            )

            # Lender check
            st.write("")
            dti_ok      = new_dti <= 0.36
            surplus_ok  = new_surplus >= 0
            st.info(
                f"**Lender DTI check:** {new_dti:.1%} vs 36% max — "
                f"{'✅ within guidelines' if dti_ok else '❌ exceeds lender guideline'}  \n"
                f"**Monthly surplus:** ${new_surplus:,.0f} — "
                f"{'✅ positive' if surplus_ok else '❌ negative — outflows exceed income'}"
            )
