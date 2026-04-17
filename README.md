# Data Folder Structure

This folder holds your personal financial data. It is **gitignored** and never
leaves your machine. Each data source has its own subfolder so new exports can
be dropped in alongside older ones — the app deduplicates automatically on load.

```
data/                        ← live data (test mode OFF)
    chase_checking/          ← Chase checking account CSVs
    chase_prime/             ← Chase Prime Visa CSVs
    chase_united/            ← Chase United Explorer CSVs
    cfcu/                    ← CFCU savings account CSVs
    payslips/                ← Chevron payslip PDFs

data_test/                   ← synthetic data (test mode ON)
    chase_checking/          ← anonymized test CSVs
    chase_prime/             ← anonymized test CSVs
    chase_united/            ← anonymized test CSVs
    cfcu/                    ← synthetic CFCU CSV
    payslips/                ← synthetic pay stub CSV
```

## How to refresh data

**Chase checking/credit cards:** Log in to chase.com → Account Activity →
Download → CSV. Drop the new file into the appropriate subfolder. The app loads
all CSVs in each folder and deduplicates by (date + amount + description).

**CFCU:** Log in to chevronfcu.org → Account → Statements → Export → CSV.
Choose a date range starting before your last export to ensure no gaps.
Drop the file into `data/cfcu/`.

**Pay stubs:** Download the latest multi-page PDF from the Chevron intranet.
Drop it into `data/payslips/`. Each page = one pay period; the parser
deduplicates by check date.

## Refresh cadence

| Source          | How often   | Notes                                  |
|-----------------|-------------|----------------------------------------|
| Chase checking  | Monthly     | Export last 3 months to catch any gaps |
| Chase cards     | Monthly     | Export last 3 months                   |
| CFCU            | Quarterly   | Or after any significant transaction   |
| Pay stubs       | After raise | Or when you want YTD accuracy          |

## FRED API key

The app fetches live economic benchmarks (mortgage rates, CPI, etc.) from the
St. Louis Fed FRED API. A free API key is required and can be obtained at:
https://fred.stlouisfed.org/docs/api/api_key.html

Store your key in a .env file in the project root (gitignored):

    FRED_API_KEY=your_key_here

Install python-dotenv if not already present:

    pip install python-dotenv
