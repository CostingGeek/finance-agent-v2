"""Generate synthetic EDGAR-grounded finance-agent questions for G3 SFT data.

Tickers come from g3/tickers.txt — deliberately disjoint from the tickers in
data/public.txt (the public eval set) and the private test set is never used.

Output: one question per line, written to g3/synthetic_questions.txt
"""
import random
import pathlib

HERE = pathlib.Path(__file__).parent
EXCHANGE = {
    "AAPL": "NASDAQ", "MSFT": "NASDAQ", "NVDA": "NASDAQ", "GOOGL": "NASDAQ",
    "META": "NASDAQ", "TSLA": "NASDAQ", "AVGO": "NASDAQ", "ORCL": "NASDAQ",
    "ADBE": "NASDAQ", "CSCO": "NASDAQ", "AMD": "NASDAQ", "QCOM": "NASDAQ",
    "TXN": "NASDAQ", "AMAT": "NASDAQ", "MU": "NASDAQ", "LRCX": "NASDAQ",
    "KLAC": "NASDAQ", "ADI": "NASDAQ", "NFLX": "NASDAQ", "IBM": "NYSE",
    "JPM": "NYSE", "BAC": "NYSE", "GS": "NYSE", "MS": "NYSE",
    "XOM": "NYSE", "CVX": "NYSE", "COP": "NYSE", "OXY": "NYSE",
    "DVN": "NYSE", "HCA": "NYSE", "UNH": "NYSE", "JNJ": "NYSE",
    "PG": "NYSE", "KO": "NYSE", "PEP": "NYSE", "COST": "NASDAQ",
    "MCD": "NYSE", "NKE": "NYSE", "DIS": "NYSE", "V": "NYSE",
    "MA": "NYSE", "AXP": "NYSE", "BLK": "NYSE", "SCHW": "NYSE",
    "CAT": "NYSE", "GE": "NYSE", "HON": "NYSE", "UPS": "NYSE", "BA": "NYSE",
}

TEMPLATES = [
    # income statement + calculator
    "For {EX}: {T}, using the most recent 10-K on EDGAR, report total revenue, operating income, and net income for the last two fiscal years. Then use the calculator tool to compute YoY revenue growth and operating margin for both years.",
    "For {EX}: {T}, find the latest 10-K income statement and compute gross margin, operating margin, and net margin for the most recent fiscal year using the calculator tool. Show the inputs you used.",
    # cash flow / balance sheet
    "For {EX}: {T}, from the latest 10-K report cash and cash equivalents, total debt, and cash flow from operations for the most recent fiscal year. Use the calculator to compute net debt and the operating cash flow margin.",
    "For {EX}: {T}, find the most recent 10-Q and report total assets, total liabilities, and current assets and liabilities. Use the calculator to compute the current ratio and working capital.",
    # MD&A
    "For {EX}: {T}, summarize the MD&A revenue discussion in the latest 10-K: which product, segment, or geography drove the largest change in revenue year over year, and by roughly how much?",
    # risk factors
    "For {EX}: {T}, list the main categories of risk factors disclosed in the latest 10-K risk factors section. Quote the specific risk factor heading that discusses competition.",
    "For {EX}: {T}, what risks does management associate with [supply chain / regulation / cybersecurity / macroeconomic conditions] in the latest 10-K? Quote the relevant disclosure.",
    # competition
    "For {EX}: {T}, who does management name as principal competitors in the Business section of the latest 10-K? Summarize the competitive factors they emphasize.",
    # 8-K guidance
    "For {EX}: {T}, find the most recent 8-K earnings release on EDGAR and report the revenue and EPS guidance for the next quarter and full year, if provided, and the comparable prior-year figures.",
    # segments
    "For {EX}: {T}, using the segment information in the latest 10-K, report revenue and operating income by segment for the most recent fiscal year. Which segment has the highest operating margin? Use the calculator.",
    # stock-based comp / other
    "For {EX}: {T}, from the latest 10-K, report stock-based compensation expense and diluted shares outstanding for the most recent fiscal year, and use the calculator to compute SBC as a percentage of revenue.",
    # two-year trend
    "For {EX}: {T}, using the last two 10-K filings, compute the two-year revenue CAGR and the change in operating margin in basis points. Use the calculator tool and cite the filings.",
]

PAIR_TEMPLATES = [
    "For {EX1}: {T1} and {EX2}: {T2}, using each company's most recent 10-K, compute return on equity (net income / shareholders' equity) for the most recent fiscal year for both. Which is higher, and by how much? Use the calculator.",
    "For {EX1}: {T1} and {EX2}: {T2}, compare inventory turnover (cost of goods sold / average inventory) for the most recent fiscal year using each 10-K. Which company turns inventory faster? Use the calculator.",
    "For {EX1}: {T1} and {EX2}: {T2}, which company disclosed more detail in the competition section of its latest 10-K, and which competitors does each name? Base your answer on the filings.",
    "For {EX1}: {T1} and {EX2}: {T2}, using the latest 10-K of each, compute the debt-to-equity ratio for both and state which is more leveraged. Use the calculator.",
]


def main(n_single=33, n_pairs=8, seed=20261217, out_name="synthetic_questions.txt"):
    rng = random.Random(seed)
    tickers = [t.strip() for t in (HERE / "tickers.txt").read_text().split() if t.strip()]
    rng.shuffle(tickers)
    questions = []
    for _ in range(n_single):
        t = rng.choice(tickers)
        tmpl = rng.choice(TEMPLATES)
        q = tmpl.format(EX=EXCHANGE[t], T=t)
        questions.append(q)
    for _ in range(n_pairs):
        t1, t2 = rng.sample(tickers, 2)
        tmpl = rng.choice(PAIR_TEMPLATES)
        q = tmpl.format(EX1=EXCHANGE[t1], T1=t1, EX2=EXCHANGE[t2], T2=t2)
        questions.append(q)
    out = HERE / out_name
    out.write_text("\n".join(questions) + "\n", encoding="utf-8")
    print(f"wrote {len(questions)} questions to {out}")


if __name__ == "__main__":
    import sys
    args = [int(a) if a.isdigit() else a for a in sys.argv[1:]]
    main(*args)
