"""
fred.py - FRED API client for market context benchmarks
Part of personal_finance_dashboard

Fetches live economic indicators from the St. Louis Fed FRED API.
Requires a free API key from https://fred.stlouisfed.org/docs/api/api_key.html
Registration takes ~2 minutes.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import requests

# ---------------------------------------------------------------------------
# Series IDs and metadata
# ---------------------------------------------------------------------------

SERIES = {
    "MORTGAGE30US": {
        "label":     "30-yr Fixed Mortgage Rate",
        "unit":      "%",
        "benchmark": None,   # informational only
        "note":      "Current new-loan rate — compare to your locked rate",
    },
    "DGS10": {
        "label":     "10-yr Treasury Yield",
        "unit":      "%",
        "benchmark": None,
        "note":      "Risk-free rate floor for opportunity cost calculations",
    },
    "FEDFUNDS": {
        "label":     "Federal Funds Rate",
        "unit":      "%",
        "benchmark": None,
        "note":      "Benchmark short-term rate set by the Fed",
    },
    "CPIAUCSL": {
        "label":     "CPI Inflation (YoY)",
        "unit":      "%",
        "benchmark": 2.0,    # Fed target
        "note":      "Fed target is 2.0% — above this erodes purchasing power",
    },
    "PSAVERT": {
        "label":     "US Personal Savings Rate",
        "unit":      "%",
        "benchmark": None,
        "note":      "National average — compare to your personal savings rate",
    },
}

FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"


# ---------------------------------------------------------------------------
# Fetcher
# ---------------------------------------------------------------------------

def fetch_fred(api_key: str, timeout: int = 8) -> dict:
    """
    Fetch latest values for all tracked FRED series.

    Returns a dict keyed by series ID:
        {
            "MORTGAGE30US": {
                "label":  "30-yr Fixed Mortgage Rate",
                "value":  6.82,
                "unit":   "%",
                "date":   "2025-03-20",
                "note":   "...",
                "benchmark": None,
            },
            "CPIAUCSL": {
                ...
                "value":  2.81,   # YoY % change, not raw index
            },
            ...
            "_fetched_at": "2026-04-09 14:32",
            "_error": None,
        }

    On any fetch failure, returns {"_error": str, "_fetched_at": ...}
    so the caller can degrade gracefully without crashing.
    """
    results = {"_fetched_at": datetime.now().strftime("%b %d, %Y %H:%M"),
               "_error": None}

    for sid, meta in SERIES.items():
        try:
            # CPI needs 13 observations for YoY calculation
            limit = 13 if sid == "CPIAUCSL" else 2
            resp = requests.get(
                FRED_BASE,
                params={
                    "series_id":  sid,
                    "api_key":    api_key,
                    "file_type":  "json",
                    "sort_order": "desc",
                    "limit":      limit,
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            obs = [o for o in resp.json()["observations"] if o["value"] != "."]

            if not obs:
                continue

            if sid == "CPIAUCSL" and len(obs) >= 13:
                # Compute YoY percentage change
                value = (float(obs[0]["value"]) - float(obs[12]["value"])) \
                        / float(obs[12]["value"]) * 100
            else:
                value = float(obs[0]["value"])

            results[sid] = {
                "label":     meta["label"],
                "value":     round(value, 2),
                "unit":      meta["unit"],
                "date":      obs[0]["date"],
                "note":      meta["note"],
                "benchmark": meta["benchmark"],
            }

        except Exception as e:
            results["_error"] = str(e)
            results[sid] = None

    return results


def format_context_row(fred_data: dict, your_mortgage_rate: float,
                       your_savings_rate: float, cfcu_apy: float = 0.10) -> list[dict]:
    """
    Build a list of context cards for display, merging FRED data with
    personal figures for direct comparison.

    Each card:
        label, market_value, your_value, your_label, delta, note, status
        status: "good" | "neutral" | "watch"
    """
    cards = []

    # 30-yr mortgage rate vs your locked rate
    if fred_data.get("MORTGAGE30US"):
        mkt = fred_data["MORTGAGE30US"]["value"]
        delta = mkt - your_mortgage_rate
        cards.append({
            "label":       "30-yr Mortgage Rate",
            "market":      f"{mkt:.2f}%",
            "yours":       f"{your_mortgage_rate:.3f}%",
            "yours_label": "Your locked rate",
            "delta":       f"{delta:+.2f}% vs market",
            "note":        "Refinancing not advantageous" if delta > 0
                           else "Your rate is above market — consider refinancing",
            "status":      "good" if delta > 0 else "watch",
        })

    # CPI vs CFCU APY
    if fred_data.get("CPIAUCSL"):
        cpi = fred_data["CPIAUCSL"]["value"]
        real_return = cfcu_apy - cpi
        cards.append({
            "label":       "CPI Inflation (YoY)",
            "market":      f"{cpi:.2f}%",
            "yours":       f"{cfcu_apy:.2f}%",
            "yours_label": "CFCU savings APY",
            "delta":       f"{real_return:+.2f}% real return",
            "note":        "Savings earning below inflation — real value eroding"
                           if real_return < 0 else "Savings keeping pace with inflation",
            "status":      "watch" if real_return < 0 else "good",
        })

    # Personal savings rate vs national
    if fred_data.get("PSAVERT"):
        national = fred_data["PSAVERT"]["value"]
        delta = your_savings_rate - national
        cards.append({
            "label":       "Personal Savings Rate",
            "market":      f"{national:.1f}%",
            "yours":       f"{your_savings_rate:.1f}%",
            "yours_label": "Your rate",
            "delta":       f"{delta:+.1f}% vs national avg",
            "note":        "Well above national average" if delta > 5
                           else "Near national average" if abs(delta) <= 2
                           else "Below national average",
            "status":      "good" if delta > 0 else "watch",
        })

    # 10-yr Treasury as opportunity cost reference
    if fred_data.get("DGS10"):
        t10 = fred_data["DGS10"]["value"]
        cards.append({
            "label":       "10-yr Treasury Yield",
            "market":      f"{t10:.2f}%",
            "yours":       "8.00%",
            "yours_label": "Your discount rate",
            "delta":       "",
            "note":        "Risk-free floor — your 8% assumption implies equity-level returns",
            "status":      "neutral",
        })

    return cards


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    API_KEY = "41c56753ea072f84363d230c39e43095"
    data = fetch_fred(API_KEY)

    if data.get("_error"):
        print(f"Error: {data['_error']}")
    else:
        print(f"Fetched at: {data['_fetched_at']}\n")
        for sid, meta in SERIES.items():
            d = data.get(sid)
            if d:
                print(f"  {d['label']:<35} {d['value']:>7.2f}{d['unit']}  ({d['date']})")

        cards = format_context_row(
            data,
            your_mortgage_rate=2.375,
            your_savings_rate=18.3,
            cfcu_apy=0.10,
        )
        print("\n--- Context cards ---")
        for c in cards:
            print(f"  [{c['status'].upper():7}] {c['label']}: "
                  f"market={c['market']} yours={c['yours']} — {c['note']}")
