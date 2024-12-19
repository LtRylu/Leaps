"""Equity curves for each (lifespan, moneyness) at self-funded optimal denom."""
import numpy as np, pandas as pd
from scipy.optimize import brentq
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False

CSV = r"C:\Users\iirya\OptionsSPY.csv"
INTERVAL_DAYS = 10; HOLD_DAYS = 252; DEPOSIT = 1_000.0; RAMP_BUYS = 26
MONEYNESS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
LIFESPANS = [1.0, 1.5, 2.0, 2.5, 3.0]
SELF_DENOMS = pd.DataFrame({
    0.00: [12,  6,  1,  2,  3], 0.05: [18,  8,  6,  2,  4],
    0.10: [26, 18, 12,  2,  4], 0.15: [26, 26, 18,  2,  6],
    0.20: [40, 40, 18, 18,  6], 0.25: [40, 40, 26, 26,  8],
    0.30: [60, 60, 40, 40, 12],
}, index=LIFESPANS)

print("Loading...")
cols = ["[QUOTE_DATE]", "[UNDERLYING_LAST]", "[EXPIRE_DATE]", "[DTE]",
        "[C_BID]", "[C_ASK]", "[STRIKE]"]
df = pd.read_csv(CSV, usecols=cols, parse_dates=["[QUOTE_DATE]", "[EXPIRE_DATE]"], low_memory=False)
df = df.rename(columns={"[QUOTE_DATE]": "quote_date", "[UNDERLYING_LAST]": "spot",
                        "[EXPIRE_DATE]": "expire_date", "[DTE]": "dte",
                        "[C_BID]": "bid", "[C_ASK]": "ask", "[STRIKE]": "strike"})
for c in ["spot", "dte", "bid", "ask", "strike"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df[(df["bid"] >= 0) & (df["ask"] > 0) & (df["bid"] <= df["ask"])]
trading_days = pd.DatetimeIndex(sorted(df["quote_date"].unique()))
df_by_date = {d: g.reset_index(drop=True) for d, g in df.groupby("quote_date", sort=False)}
spot_series = df.groupby("quote_date")["spot"].first().sort_index()

def find_contract(quote_date, lifespan_years, moneyness):
    chain = df_by_date.get(quote_date)
    if chain is None or len(chain) == 0: return None
    target = lifespan_years * 365.25
    near = chain[(chain["dte"] - target).abs() <= 120]
    if len(near) == 0: return None
    chosen_dte = near.iloc[(near["dte"] - target).abs().argmin()]["dte"]
    same_exp = chain[chain["dte"] == chosen_dte]
    spot = float(same_exp["spot"].iloc[0])
    target_K = spot * (1.0 + moneyness)
    return same_exp.iloc[(same_exp["strike"] - target_K).abs().argmin()]

def lookup_contract(quote_date, expire_date, strike):
    chain = df_by_date.get(quote_date)
    if chain is None: return None
    sub = chain[(chain["expire_date"] == expire_date) &
                (np.isclose(chain["strike"], strike, atol=0.01))]
    return sub.iloc[0] if len(sub) else None

def simulate(lifespan, moneyness, denom):
    cash = 0.0; positions = []; eq_log = []; cashflows = []
    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = set(range(0, last_buy_i + 1, INTERVAL_DAYS))
    buy_count = 0
    for i in range(n):
        today = trading_days[i]
        still = []
        for p in positions:
            if p["sell_idx"] == i:
                S_now = float(spot_series.iloc[i])
                row = lookup_contract(today, p["expire_date"], p["strike"])
                sell_px = float(row["bid"]) if row is not None else max(S_now - p["strike"], 0.0)
                cash += p["units"] * sell_px
            else: still.append(p)
        positions = still
        if i in buy_idxs:
            existing_cash = cash
            if buy_count < RAMP_BUYS:
                cash += DEPOSIT
                cashflows.append((today, -DEPOSIT))
            buy_size = (DEPOSIT if buy_count < RAMP_BUYS else 0) + existing_cash / denom
            if buy_size > cash: buy_size = cash
            if buy_size > 0:
                pick = find_contract(today, lifespan, moneyness)
                if pick is not None and float(pick["ask"]) > 0:
                    ask = float(pick["ask"])
                    units = buy_size / ask
                    positions.append({"buy_idx": i, "sell_idx": i + HOLD_DAYS,
                                      "units": units,
                                      "expire_date": pick["expire_date"],
                                      "strike": float(pick["strike"])})
                    cash -= buy_size
            buy_count += 1
        S_now = float(spot_series.iloc[i])
        mtm = 0.0
        for p in positions:
            row = lookup_contract(today, p["expire_date"], p["strike"])
            if row is not None and float(row["bid"]) > 0:
                mtm += p["units"] * float(row["bid"])
            else:
                mtm += p["units"] * max(S_now - p["strike"], 0.0)
        eq_log.append(cash + mtm)
    eq = pd.Series(eq_log, index=trading_days)
    cashflows.append((trading_days[-1], eq.iloc[-1]))
    return eq, cashflows

def simulate_stock():
    cash = 0.0; positions = []; eq_log = []; cashflows = []
    n = len(trading_days)
    buy_idxs = set(range(0, n - HOLD_DAYS, INTERVAL_DAYS))
    buy_count = 0
    for i in range(n):
        today = trading_days[i]; S_now = float(spot_series.iloc[i])
        still = []
        for p in positions:
            if p["sell_idx"] == i: cash += p["units"] * S_now
            else: still.append(p)
        positions = still
        if i in buy_idxs:
            if buy_count < RAMP_BUYS:
                cash += DEPOSIT
                cashflows.append((today, -DEPOSIT))
            if cash > 0:
                positions.append({"sell_idx": i + HOLD_DAYS, "units": cash / S_now})
                cash = 0
            buy_count += 1
        mtm = sum(p["units"] * S_now for p in positions)
        eq_log.append(cash + mtm)
    eq = pd.Series(eq_log, index=trading_days)
    cashflows.append((trading_days[-1], eq.iloc[-1]))
    return eq, cashflows

def xirr(cfs):
    t0 = cfs[0][0]
    times = np.array([(c[0] - t0).days / 365.25 for c in cfs])
    amts = np.array([c[1] for c in cfs])
    def npv(r): return np.sum(amts / (1 + r) ** times)
    try: return brentq(npv, -0.999, 100.0, maxiter=500)
    except Exception: return np.nan

def fmt_money(x):
    if x >= 1e9: return rf"\${x/1e9:.2f}B"
    if x >= 1e6: return rf"\${x/1e6:.2f}M"
    if x >= 1e3: return rf"\${x/1e3:.0f}k"
    return rf"\${x:.0f}"

stock_eq, stock_cfs = simulate_stock()
stock_irr = xirr(stock_cfs)
stock_dd  = (stock_eq / stock_eq.cummax().replace(0, np.nan) - 1.0).min()
print(f"STOCK: {fmt_money(stock_eq.iloc[-1])} IRR {stock_irr*100:.1f}% DD {stock_dd*100:.0f}%")

print("Running 35 cells...")
curves = {}
for L in LIFESPANS:
    for m in MONEYNESS:
        d = int(SELF_DENOMS.loc[L, m])
        eq, cfs = simulate(L, m, d)
        irr = xirr(cfs)
        dd  = (eq / eq.cummax().replace(0, np.nan) - 1.0).min()
        curves[(L, m)] = (eq, irr, dd, d)
    print(f"  L={L:.1f} done")

# 5 rows (lifespan) x 7 cols (moneyness) grid
fig, axes = plt.subplots(len(LIFESPANS), len(MONEYNESS), figsize=(28, 18), sharex=True)
for i, L in enumerate(LIFESPANS):
    for j, m in enumerate(MONEYNESS):
        ax = axes[len(LIFESPANS) - 1 - i, j]   # invert so lifespan grows up
        eq, irr, dd, d = curves[(L, m)]
        ax.plot(eq.index, eq.clip(lower=1), color="C0", linewidth=1.4, label="strategy")
        ax.plot(stock_eq.index, stock_eq.clip(lower=1), color="grey", linewidth=1.0,
                ls="--", label="stock")
        ax.axhline(26_000, color="k", lw=0.5, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(1, 5e6)
        ax.set_title(f"{L:.1f}y / {int(m*100)}% OTM (1/{d})\n"
                     f"{fmt_money(eq.iloc[-1])} IRR {irr*100:.1f}% DD {dd*100:.0f}%",
                     fontsize=10)
        ax.grid(alpha=0.3, which="both")
        if j == 0:
            ax.set_ylabel(rf"\${L:.1f}y" + r" lifespan ($, log)", fontsize=11)
        if i == 0:
            ax.set_xlabel(f"{int(m*100)}% OTM")

# common legend on first subplot
axes[0, 0].legend(fontsize=9, loc="upper left")

plt.suptitle(rf"Equity curves: every cell, self-funded \$26k year-1, optimal denom  "
             rf"(stock dashed for ref, \$26k line dotted)", fontsize=13)
plt.tight_layout()
out = r"C:\Users\iirya\leap_all_curves.png"
plt.savefig(out, dpi=140)
print(f"\nSaved chart -> {out}")
