"""
Compare three stock-only strategies on the same SPY data to explain
why the bankroll-model 'STOCK' control returns 4.9% CAGR.
"""
import numpy as np, pandas as pd, yfinance as yf

START, END = "2000-01-01", "2025-12-31"
INTERVAL_DAYS, HOLD_DAYS = 10, 252
INVEST_FRACTION, START_CASH = 1.0/26.0, 26_000.0
DIV_YIELD = 0.017

spy = yf.download("SPY", start=START, end=END, auto_adjust=False, progress=False)
px = spy["Adj Close"].squeeze()  # already includes dividends
df = pd.DataFrame({"spy": px}).dropna()
n = len(df)

# ---- 1) Buy & hold: drop $26k in SPY on day 1, hold to end ----
S0, ST = df["spy"].iloc[0], df["spy"].iloc[-1]
bh_final = START_CASH * ST / S0
yrs = (df.index[-1] - df.index[0]).days / 365.25
bh_cagr = (bh_final / START_CASH) ** (1/yrs) - 1

# ---- 2) Pure DCA: buy $1000 every 2 weeks, never sell ----
dca_invested, dca_shares = 0.0, 0.0
for i in range(0, n, INTERVAL_DAYS):
    dca_invested += 1000.0
    dca_shares   += 1000.0 / float(df["spy"].iloc[i])
dca_final = dca_shares * float(df["spy"].iloc[-1])
# CAGR using time-weighted invested $: avg dollar was in market for ~half the period
dca_cagr_simple = (dca_final / dca_invested) ** (1/(yrs/2)) - 1   # rough

# ---- 3) Bankroll model (matches main script's STOCK leg) ----
cash = START_CASH
positions = []
for i in range(n):
    # settle
    still = []
    for p in positions:
        if p["sell_idx"] == i:
            cash += p["units"] * float(df["spy"].iloc[i]) * (1 + DIV_YIELD)
        else:
            still.append(p)
    positions = still
    # buy
    if i % INTERVAL_DAYS == 0 and i + HOLD_DAYS < n and cash > 0:
        size = cash * INVEST_FRACTION
        positions.append({"sell_idx": i + HOLD_DAYS,
                          "units": size / float(df["spy"].iloc[i])})
        cash -= size
br_mtm = sum(p["units"] * float(df["spy"].iloc[-1]) for p in positions)
br_final = cash + br_mtm
br_cagr = (br_final / START_CASH) ** (1/yrs) - 1

# Average % of bankroll sitting in cash over the run
# (re-run to log)
cash = START_CASH; positions = []
cash_pct = []
for i in range(n):
    still = []
    for p in positions:
        if p["sell_idx"] == i:
            cash += p["units"] * float(df["spy"].iloc[i]) * (1 + DIV_YIELD)
        else:
            still.append(p)
    positions = still
    if i % INTERVAL_DAYS == 0 and i + HOLD_DAYS < n and cash > 0:
        size = cash * INVEST_FRACTION
        positions.append({"sell_idx": i + HOLD_DAYS,
                          "units": size / float(df["spy"].iloc[i])})
        cash -= size
    mtm = sum(p["units"] * float(df["spy"].iloc[i]) for p in positions)
    if cash + mtm > 0:
        cash_pct.append(cash / (cash + mtm))
avg_cash_pct = np.mean(cash_pct)

print(f"Period: {df.index[0].date()} -> {df.index[-1].date()} ({yrs:.1f} yrs)")
print(f"SPY raw price return: {(ST/S0 - 1)*100:.1f}%   "
      f"(Adj Close already includes dividends)\n")

print(f"1) Lump-sum buy & hold $26k of SPY (Jan 2000):")
print(f"   final = ${bh_final:,.0f}, CAGR = {bh_cagr*100:.2f}%\n")

print(f"2) Pure DCA $1000/2wks, never sell:")
print(f"   invested ${dca_invested:,.0f}, final ${dca_final:,.0f}, "
      f"multiple {dca_final/dca_invested:.2f}x\n")

print(f"3) Bankroll model w/ 1/26 sizing + 1y holds (the script's STOCK leg):")
print(f"   final = ${br_final:,.0f}, CAGR = {br_cagr*100:.2f}%")
print(f"   average cash drag: {avg_cash_pct*100:.1f}% of bankroll sitting idle\n")

# Decomposition of the lost return
print(f"Gap: lump-sum {bh_cagr*100:.2f}% -> bankroll {br_cagr*100:.2f}% "
      f"= {(bh_cagr - br_cagr)*100:.2f} pts/yr lost to cash drag + DCA timing")
