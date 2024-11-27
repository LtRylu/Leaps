"""
Compare LEAP strategy vs leveraged ETFs (simulated 2x and 3x SPY).
Same setup: $26k initial, $1k/2wks from existing cash (year 1), then full reinvest.
"""
import numpy as np, pandas as pd
from scipy.optimize import brentq
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False

CSV = r"C:\Users\iirya\OptionsSPY.csv"
INTERVAL_DAYS = 10; HOLD_DAYS = 252
INITIAL_CASH  = 26_000.0
RAMP_BUYS     = 26
RAMP_SIZE     = 1_000.0

# Leveraged ETF assumptions
EXPENSE_2X = 0.0091     # SSO ~0.91% annual
EXPENSE_3X = 0.0091     # UPRO ~0.91% annual
# borrowing cost is embedded in daily reset mechanics; we model only expense ratio
# (so this is slightly optimistic for ETF; real-world ETFs also have small tracking err)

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

# Build leveraged-ETF NAV series (daily reset model)
spy_daily_ret = spot_series.pct_change().fillna(0)
nav_2x = (1 + 2 * spy_daily_ret - EXPENSE_2X / 252).cumprod() * spot_series.iloc[0]
nav_3x = (1 + 3 * spy_daily_ret - EXPENSE_3X / 252).cumprod() * spot_series.iloc[0]
print(f"  SPY {trading_days[0].date()} -> {trading_days[-1].date()}")
print(f"  SPY total return: {(spot_series.iloc[-1]/spot_series.iloc[0] - 1)*100:.1f}%")
print(f"  Sim 2x ETF total: {(nav_2x.iloc[-1]/nav_2x.iloc[0] - 1)*100:.1f}%")
print(f"  Sim 3x ETF total: {(nav_3x.iloc[-1]/nav_3x.iloc[0] - 1)*100:.1f}%")

def simulate_etf(nav_series):
    """$26k initial cash, $1k/2wks for year 1, then full reinvest into ETF."""
    cash = INITIAL_CASH; shares = 0.0; eq_log = []
    cashflows = [(trading_days[0], -INITIAL_CASH)]
    n = len(trading_days)
    buy_idxs = set(range(0, n - HOLD_DAYS, INTERVAL_DAYS))
    buy_count = 0
    for i in range(n):
        today = trading_days[i]; nav = float(nav_series.iloc[i])
        if i in buy_idxs and cash > 0:
            if buy_count < RAMP_BUYS:
                take = min(RAMP_SIZE, cash)
            else:
                take = cash
            shares += take / nav
            cash -= take
            buy_count += 1
        eq_log.append(cash + shares * nav)
    eq = pd.Series(eq_log, index=trading_days)
    cashflows.append((trading_days[-1], eq.iloc[-1]))
    return eq, cashflows

# ---- LEAP blend_3 (the baseline) ----
BLEND_COMPONENTS = [(2.5, 0.00, 2), (2.0, 0.00, 6), (1.0, 0.10, 26)]

def find_call(quote_date, lifespan_years, moneyness):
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

def lookup_call(quote_date, expire_date, strike):
    chain = df_by_date.get(quote_date)
    if chain is None: return None
    sub = chain[(chain["expire_date"] == expire_date) &
                (np.isclose(chain["strike"], strike, atol=0.01))]
    return sub.iloc[0] if len(sub) else None

def simulate_leap_blend():
    n_comp = len(BLEND_COMPONENTS)
    states = [{"cash": INITIAL_CASH / n_comp, "positions": []} for _ in BLEND_COMPONENTS]
    eq_log = []
    cashflows = [(trading_days[0], -INITIAL_CASH)]
    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = set(range(0, last_buy_i + 1, INTERVAL_DAYS))
    buy_count = 0
    for i in range(n):
        today = trading_days[i]; S_now = float(spot_series.iloc[i])
        for s in states:
            still = []
            for p in s["positions"]:
                if p["sell_idx"] == i:
                    row = lookup_call(today, p["expire_date"], p["strike"])
                    sell_px = float(row["bid"]) if row is not None else max(S_now - p["strike"], 0.0)
                    s["cash"] += p["units"] * sell_px
                else: still.append(p)
            s["positions"] = still
        if i in buy_idxs:
            for s, comp in zip(states, BLEND_COMPONENTS):
                L, m, denom = comp
                if buy_count < RAMP_BUYS:
                    buy_size = min(RAMP_SIZE / n_comp, s["cash"])
                else:
                    buy_size = s["cash"] / denom
                if buy_size > 0:
                    pick = find_call(today, L, m)
                    if pick is not None and float(pick["ask"]) > 0:
                        ask = float(pick["ask"])
                        units = buy_size / ask
                        s["positions"].append({"buy_idx": i, "sell_idx": i + HOLD_DAYS,
                                               "units": units,
                                               "expire_date": pick["expire_date"],
                                               "strike": float(pick["strike"])})
                        s["cash"] -= buy_size
            buy_count += 1
        total = 0.0
        for s in states:
            mtm = 0.0
            for p in s["positions"]:
                row = lookup_call(today, p["expire_date"], p["strike"])
                if row is not None and float(row["bid"]) > 0:
                    mtm += p["units"] * float(row["bid"])
                else:
                    mtm += p["units"] * max(S_now - p["strike"], 0.0)
            total += s["cash"] + mtm
        eq_log.append(total)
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

print("\nRunning all four strategies...")
results = {}
for name, fn in [("SPY 1x", lambda: simulate_etf(spot_series)),
                  ("SSO 2x (sim)", lambda: simulate_etf(nav_2x)),
                  ("UPRO 3x (sim)", lambda: simulate_etf(nav_3x))]:
    eq, cfs = fn()
    irr = xirr(cfs); dd = (eq / eq.cummax() - 1.0).min()
    results[name] = (eq, irr, dd)
    print(f"  {name}: {fmt_money(eq.iloc[-1])}  IRR {irr*100:.2f}%  DD {dd*100:.1f}%")

print("  LEAP blend_3...")
eq, cfs = simulate_leap_blend()
irr = xirr(cfs); dd = (eq / eq.cummax() - 1.0).min()
results["LEAP blend_3"] = (eq, irr, dd)
print(f"  LEAP blend_3: {fmt_money(eq.iloc[-1])}  IRR {irr*100:.2f}%  DD {dd*100:.1f}%")

summary = pd.DataFrame({
    name: {
        "Final $": fmt_money(eq.iloc[-1]),
        "IRR %": f"{irr*100:.2f}",
        "Max DD %": f"{dd*100:.1f}",
        "DD/IRR": f"{abs(dd*100/(irr*100)):.2f}" if irr > 0 else "n/a",
    } for name, (eq, irr, dd) in results.items()
}).T
pd.set_option("display.width", 200)
print("\n=== LEAP vs Leveraged ETF comparison ===")
print(summary.to_string())

fig, axes = plt.subplots(1, 2, figsize=(20, 8))
colors = {"SPY 1x": "k", "SSO 2x (sim)": "C0", "UPRO 3x (sim)": "C1", "LEAP blend_3": "C3"}

ax = axes[0]
for name, (eq, irr, dd) in results.items():
    label = f"{name}: {fmt_money(eq.iloc[-1])} IRR {irr*100:.1f}% DD {dd*100:.0f}%"
    ax.plot(eq.index, eq, linewidth=1.8, label=label, color=colors[name])
ax.set_yscale("log")
ax.set_title("Equity curves (log) - same $26k initial + $1k/2wks year 1")
ax.set_ylabel(r"Bankroll (\$, log)")
ax.legend(fontsize=11); ax.grid(alpha=0.3, which="both")

ax = axes[1]
for name, (eq, irr, dd) in results.items():
    rmax = eq.cummax()
    ddc = (eq / rmax - 1.0) * 100
    ax.plot(eq.index, ddc, linewidth=1.5, label=name, color=colors[name])
ax.set_title("Drawdown over time")
ax.set_ylabel("DD %"); ax.legend(fontsize=11); ax.grid(alpha=0.3)
ax.axhline(0, color="k", lw=0.5)

plt.tight_layout()
out = r"C:\Users\iirya\leap_vs_levered.png"
plt.savefig(out, dpi=150)
print(f"\nSaved chart -> {out}")
