"""
Diversified LEAP portfolio: equal-weighted blend of the Kelly-sized top cells.

Robustness rationale:
  - Each component runs at its OWN optimal denom (from the prior sweep).
  - Equal weights — no fitted allocation.
  - Different (lifespan, moneyness) cells wipe out at different times,
    so portfolio drawdowns are smaller than any single component's.

We compare:
  A) single best strategy (2.5y ATM at denom=2)
  B) equal-weighted blend of three cells across the Kelly-optimal frontier:
       - 2.5y ATM (denom=2)   "long+stable"
       - 2.0y ATM (denom=6)   "medium"
       - 1.0y 10% OTM (denom=26)  "short+lottery, Kelly-sized"
  C) wider blend of five cells.

All against the STOCK control.
"""
import numpy as np, pandas as pd
from scipy.optimize import brentq
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False

CSV = r"C:\Users\iirya\OptionsSPY.csv"
INTERVAL_DAYS = 10
HOLD_DAYS     = 252
DEPOSIT       = 1_000.0     # PER COMPONENT per buy day

# component definitions: (lifespan, moneyness, denom)
PORTFOLIOS = {
    "single_2.5y_ATM":     [(2.5, 0.00, 2)],
    "blend_3":             [(2.5, 0.00, 2), (2.0, 0.00, 6), (1.0, 0.10, 26)],
    "blend_5":             [(2.5, 0.00, 2), (2.0, 0.00, 6), (1.5, 0.00, 6),
                            (1.0, 0.05, 26), (1.0, 0.10, 26)],
    "stock_only":          [],   # special, handled below
}

# total external deposit per period is the SAME across all portfolios
# (each component gets DEPOSIT / n_components so totals match)
PER_PERIOD_DEPOSIT = 1_000.0

# -------- load --------
print("Loading OptionsSPY.csv...")
cols = ["[QUOTE_DATE]", "[UNDERLYING_LAST]", "[EXPIRE_DATE]", "[DTE]",
        "[C_BID]", "[C_ASK]", "[STRIKE]"]
dtype = {"[UNDERLYING_LAST]": "float32", "[DTE]": "float32",
         "[C_BID]": "float32", "[C_ASK]": "float32", "[STRIKE]": "float32"}
df = pd.read_csv(CSV, usecols=cols, dtype=dtype,
                 parse_dates=["[QUOTE_DATE]", "[EXPIRE_DATE]"])
df.columns = ["quote_date", "spot", "expire_date", "dte", "bid", "ask", "strike"]
df = df[(df["bid"] >= 0) & (df["ask"] > 0) & (df["bid"] <= df["ask"])]
print(f"  rows: {len(df):,}")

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

def simulate_portfolio(components, deposit_total=PER_PERIOD_DEPOSIT):
    """components: list of (lifespan, moneyness, denom).
    Each component is its own sub-bankroll receiving (deposit_total/n) per period.
    No cross-cash flow between components.
    Returns combined equity curve + cashflows."""
    n_comp = max(1, len(components))
    per_comp_deposit = deposit_total / n_comp
    states = [{"cash": 0.0, "positions": []} for _ in components]
    equity_log = []
    cashflows = []
    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = set(range(0, last_buy_i + 1, INTERVAL_DAYS))

    for i in range(n):
        today = trading_days[i]
        # 1) settle each component
        for s in states:
            still = []
            for p in s["positions"]:
                if p["sell_idx"] == i:
                    S_now = float(spot_series.iloc[i])
                    row = lookup_contract(today, p["expire_date"], p["strike"])
                    sell_px = float(row["bid"]) if row is not None else max(S_now - p["strike"], 0.0)
                    s["cash"] += p["units"] * sell_px
                else:
                    still.append(p)
            s["positions"] = still

        # 2) buys
        if i in buy_idxs:
            cashflows.append((today, -deposit_total))
            for s, comp in zip(states, components):
                L, m, denom = comp
                existing = s["cash"]
                s["cash"] += per_comp_deposit
                buy_size = per_comp_deposit + existing / denom
                if buy_size > s["cash"]: buy_size = s["cash"]
                if buy_size > 0:
                    pick = find_contract(today, L, m)
                    if pick is not None and float(pick["ask"]) > 0:
                        ask = float(pick["ask"])
                        units = buy_size / ask
                        s["positions"].append({
                            "buy_idx": i, "sell_idx": i + HOLD_DAYS,
                            "units": units, "expire_date": pick["expire_date"],
                            "strike": float(pick["strike"])
                        })
                        s["cash"] -= buy_size

        # 3) MTM
        S_now = float(spot_series.iloc[i])
        total_eq = 0.0
        for s in states:
            mtm = 0.0
            for p in s["positions"]:
                row = lookup_contract(today, p["expire_date"], p["strike"])
                if row is not None and float(row["bid"]) > 0:
                    mtm += p["units"] * float(row["bid"])
                else:
                    mtm += p["units"] * max(S_now - p["strike"], 0.0)
            total_eq += s["cash"] + mtm
        equity_log.append((today, total_eq))

    eq = pd.DataFrame(equity_log, columns=["date", "equity"]).set_index("date")
    cashflows.append((trading_days[-1], eq["equity"].iloc[-1]))
    return eq, cashflows

def simulate_stock(deposit_total=PER_PERIOD_DEPOSIT):
    cash = 0.0; shares = 0.0
    equity_log, cashflows = [], []
    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = set(range(0, last_buy_i + 1, INTERVAL_DAYS))
    open_positions = []   # for fairness: also use 1y rolling like options
    for i in range(n):
        today = trading_days[i]
        S_now = float(spot_series.iloc[i])
        still = []
        for p in open_positions:
            if p["sell_idx"] == i:
                cash += p["units"] * S_now
            else:
                still.append(p)
        open_positions = still
        if i in buy_idxs:
            cashflows.append((today, -deposit_total))
            cash += deposit_total
            buy_size = cash    # FULL reinvest for stock (cash drag = 0)
            units = buy_size / S_now
            open_positions.append({"buy_idx": i, "sell_idx": i + HOLD_DAYS, "units": units})
            cash -= buy_size
        mtm = sum(p["units"] * S_now for p in open_positions)
        equity_log.append((today, cash + mtm))
    eq = pd.DataFrame(equity_log, columns=["date", "equity"]).set_index("date")
    cashflows.append((trading_days[-1], eq["equity"].iloc[-1]))
    return eq, cashflows

def xirr(cfs):
    t0 = cfs[0][0]
    times = np.array([(c[0] - t0).days / 365.25 for c in cfs])
    amts = np.array([c[1] for c in cfs])
    def npv(r): return np.sum(amts / (1 + r) ** times)
    try: return brentq(npv, -0.999, 100.0, maxiter=500)
    except Exception: return np.nan

# -------- run --------
print("\nRunning portfolios...")
results = {}
for name, comps in PORTFOLIOS.items():
    if name == "stock_only":
        eq, cfs = simulate_stock()
    else:
        eq, cfs = simulate_portfolio(comps)
    results[name] = (eq, cfs)
    print(f"  {name} done: final ${eq['equity'].iloc[-1]:,.0f}")

# -------- summarize --------
def stratstats(eq, cfs):
    final = eq["equity"].iloc[-1]
    irr = xirr(cfs)
    rmax = eq["equity"].cummax().replace(0, np.nan)
    dd = (eq["equity"] / rmax - 1.0).min()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    ext = -sum(c[1] for c in cfs if c[1] < 0)
    # rolling 1-year IRR-equivalent volatility from monthly equity returns
    monthly = eq["equity"].resample("M").last().pct_change().dropna()
    return pd.Series({
        "final_equity": final, "external_in": ext,
        "multiple": final / ext if ext > 0 else np.nan,
        "irr": irr, "max_drawdown": dd,
        "monthly_vol_ann": monthly.std() * np.sqrt(12),
        "monthly_sharpe": (monthly.mean() * 12 - 0.025) / (monthly.std() * np.sqrt(12)),
    })

summary = pd.DataFrame({k: stratstats(eq, cfs) for k, (eq, cfs) in results.items()}).T
summary = summary.sort_values("irr", ascending=False)
pd.set_option("display.float_format", lambda x: f"{x:>14,.4f}")
pd.set_option("display.width", 200)
print("\n=== Portfolio comparison ===")
print(summary.to_string())

# -------- plot --------
def fmt_money(x):
    if pd.isna(x): return "n/a"
    if x >= 1e9: return rf"\${x/1e9:.1f}B"
    if x >= 1e6: return rf"\${x/1e6:.2f}M"
    if x >= 1e3: return rf"\${x/1e3:.0f}k"
    return rf"\${x:.0f}"

fig, axes = plt.subplots(1, 2, figsize=(20, 8))

# (1) equity curves
ax = axes[0]
colors = {"single_2.5y_ATM": "C0", "blend_3": "C2", "blend_5": "C3", "stock_only": "k"}
for name, (eq, cfs) in results.items():
    row = summary.loc[name]
    label = (f"{name}: {fmt_money(row['final_equity'])}  "
             f"IRR {row['irr']*100:.1f}%  DD {row['max_drawdown']*100:.0f}%")
    ax.plot(eq.index, eq["equity"].clip(lower=1), linewidth=1.8,
            label=label, color=colors.get(name))
ax.set_yscale("log")
ax.set_title(r"Equity (\$1k/2wks total deposit, 1k spread evenly across components)")
ax.set_ylabel(r"Bankroll (\$, log)")
ax.legend(fontsize=11); ax.grid(alpha=0.3, which="both")

# (2) drawdown curves
ax = axes[1]
for name, (eq, cfs) in results.items():
    rmax = eq["equity"].cummax()
    dd = (eq["equity"] / rmax.replace(0, np.nan) - 1.0) * 100
    ax.plot(eq.index, dd, linewidth=1.6, label=name, color=colors.get(name))
ax.set_title("Drawdown over time (%)")
ax.set_ylabel("Drawdown (%)")
ax.legend(fontsize=11); ax.grid(alpha=0.3)
ax.axhline(0, color="k", lw=0.5)

plt.tight_layout()
out = r"C:\Users\iirya\leap_portfolio.png"
plt.savefig(out, dpi=150)
print(f"\nSaved chart -> {out}")
