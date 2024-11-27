"""
Layered improvements on the blend_3 portfolio:
  baseline    = blend_3 (2.5y ATM + 2.0y ATM + 1.0y/10% OTM @ Kelly denoms)
  + IV-aware  = halve buy when current option IV > 80th pct of trailing 252-day history
  + ITM roll  = when delta > 0.95, sell early and re-buy ATM same-day with proceeds
  + both
"""
import numpy as np, pandas as pd
from collections import deque
from scipy.optimize import brentq
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False

CSV = r"C:\Users\iirya\OptionsSPY.csv"
INTERVAL_DAYS = 10
HOLD_DAYS     = 252
PER_PERIOD_DEPOSIT = 1_000.0

COMPONENTS = [(2.5, 0.00, 2),
              (2.0, 0.00, 6),
              (1.0, 0.10, 26)]

# ---- IV sizing config
IV_LOOKBACK_BUYS = 26     # last 1 year of buys per strategy
IV_HIGH_PCT      = 0.80   # above 80th pct → halve
IV_LOW_PCT       = 0.20   # below 20th pct → boost (but keep 1.0 to stay conservative)
IV_HIGH_MULT     = 0.5
IV_LOW_MULT      = 1.0    # don't increase — defensive only

# ---- ITM roll config
ROLL_DELTA_THRESHOLD = 0.95

# -------- load --------
print("Loading OptionsSPY.csv (with IV + delta)...")
cols = ["[QUOTE_DATE]", "[UNDERLYING_LAST]", "[EXPIRE_DATE]", "[DTE]",
        "[C_BID]", "[C_ASK]", "[STRIKE]", "[C_IV]", "[C_DELTA]"]
df = pd.read_csv(CSV, usecols=cols,
                 parse_dates=["[QUOTE_DATE]", "[EXPIRE_DATE]"], low_memory=False)
print(f"  raw rows: {len(df):,}")
# pandas returns usecols in CSV order, NOT the order I listed. Rename by name.
rename_map = {"[QUOTE_DATE]": "quote_date", "[UNDERLYING_LAST]": "spot",
              "[EXPIRE_DATE]": "expire_date", "[DTE]": "dte",
              "[C_DELTA]": "delta", "[C_IV]": "iv",
              "[C_BID]": "bid", "[C_ASK]": "ask", "[STRIKE]": "strike"}
df = df.rename(columns=rename_map)
for c in ["spot", "dte", "bid", "ask", "strike", "iv", "delta"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df[(df["bid"] >= 0) & (df["ask"] > 0) & (df["bid"] <= df["ask"])]
print(f"  after clean: {len(df):,}")
for c in ["spot", "dte", "bid", "ask", "strike", "iv", "delta"]:
    df[c] = df[c].astype("float32")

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

def simulate_blend(components=COMPONENTS, use_iv_sizing=False, use_itm_roll=False):
    n_comp = len(components)
    per_comp_deposit = PER_PERIOD_DEPOSIT / n_comp
    states = [{"cash": 0.0, "positions": [], "iv_history": deque(maxlen=IV_LOOKBACK_BUYS)}
              for _ in components]
    equity_log = []
    cashflows = []
    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = set(range(0, last_buy_i + 1, INTERVAL_DAYS))

    for i in range(n):
        today = trading_days[i]

        # 1) settle matured positions per component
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

        # 2) ITM-roll check (every day, before buy step)
        if use_itm_roll:
            for s, comp in zip(states, components):
                L, m, denom = comp
                still_after_roll = []
                for p in s["positions"]:
                    row = lookup_contract(today, p["expire_date"], p["strike"])
                    triggered = False
                    if row is not None and not pd.isna(row["delta"]) and float(row["delta"]) >= ROLL_DELTA_THRESHOLD:
                        # sell early at bid
                        proceeds = p["units"] * float(row["bid"])
                        # re-buy ATM with same lifespan, sized to proceeds
                        pick = find_contract(today, L, 0.0)   # ATM regardless of original m
                        if pick is not None and float(pick["ask"]) > 0:
                            ask = float(pick["ask"])
                            new_units = proceeds / ask
                            still_after_roll.append({
                                "buy_idx": i,
                                "sell_idx": min(i + HOLD_DAYS, n - 1),
                                "units": new_units,
                                "expire_date": pick["expire_date"],
                                "strike": float(pick["strike"]),
                            })
                            triggered = True
                    if not triggered:
                        still_after_roll.append(p)
                s["positions"] = still_after_roll

        # 3) scheduled buys
        if i in buy_idxs:
            cashflows.append((today, -PER_PERIOD_DEPOSIT))
            for s, comp in zip(states, components):
                L, m, denom = comp
                existing = s["cash"]
                s["cash"] += per_comp_deposit
                buy_size = per_comp_deposit + existing / denom
                if buy_size > s["cash"]: buy_size = s["cash"]

                pick = find_contract(today, L, m)
                if pick is None or float(pick["ask"]) <= 0:
                    continue
                ask = float(pick["ask"])
                iv = float(pick["iv"])

                # IV-aware sizing
                size_mult = 1.0
                if use_iv_sizing and len(s["iv_history"]) >= 8:
                    hist = np.array(s["iv_history"])
                    pct = (hist < iv).mean()
                    if pct > IV_HIGH_PCT:
                        size_mult = IV_HIGH_MULT
                    elif pct < IV_LOW_PCT:
                        size_mult = IV_LOW_MULT
                s["iv_history"].append(iv)

                buy_size = buy_size * size_mult
                if buy_size <= 0: continue

                units = buy_size / ask
                s["positions"].append({
                    "buy_idx": i, "sell_idx": i + HOLD_DAYS,
                    "units": units, "expire_date": pick["expire_date"],
                    "strike": float(pick["strike"])
                })
                s["cash"] -= buy_size

        # 4) MTM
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

def simulate_stock():
    cash = 0.0; equity_log, cashflows = [], []
    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = set(range(0, last_buy_i + 1, INTERVAL_DAYS))
    open_pos = []
    for i in range(n):
        today = trading_days[i]; S_now = float(spot_series.iloc[i])
        still = []
        for p in open_pos:
            if p["sell_idx"] == i: cash += p["units"] * S_now
            else: still.append(p)
        open_pos = still
        if i in buy_idxs:
            cashflows.append((today, -PER_PERIOD_DEPOSIT))
            cash += PER_PERIOD_DEPOSIT
            buy = cash; units = buy / S_now
            open_pos.append({"sell_idx": i + HOLD_DAYS, "units": units})
            cash -= buy
        mtm = sum(p["units"] * S_now for p in open_pos)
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

print("\nRunning portfolios...")
results = {}
results["stock_only"]      = simulate_stock()
print("  stock done")
results["blend_3"]         = simulate_blend()
print("  blend_3 baseline done")
results["blend_3_IV"]      = simulate_blend(use_iv_sizing=True)
print("  blend_3 + IV sizing done")
results["blend_3_roll"]    = simulate_blend(use_itm_roll=True)
print("  blend_3 + ITM roll done")
results["blend_3_IV_roll"] = simulate_blend(use_iv_sizing=True, use_itm_roll=True)
print("  blend_3 + both done")

def stratstats(eq, cfs):
    final = eq["equity"].iloc[-1]
    irr = xirr(cfs)
    rmax = eq["equity"].cummax().replace(0, np.nan)
    dd = (eq["equity"] / rmax - 1.0).min()
    monthly = eq["equity"].resample("ME").last().pct_change().dropna()
    ext = -sum(c[1] for c in cfs if c[1] < 0)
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
print("\n=== Layered improvements ===")
print(summary.to_string())

def fmt_money(x):
    if pd.isna(x): return "n/a"
    if x >= 1e9: return rf"\${x/1e9:.2f}B"
    if x >= 1e6: return rf"\${x/1e6:.2f}M"
    if x >= 1e3: return rf"\${x/1e3:.0f}k"
    return rf"\${x:.0f}"

fig, axes = plt.subplots(1, 2, figsize=(20, 8))
colors = {"stock_only": "k", "blend_3": "C0", "blend_3_IV": "C2",
          "blend_3_roll": "C3", "blend_3_IV_roll": "C4"}
ax = axes[0]
for name, (eq, cfs) in results.items():
    row = summary.loc[name]
    label = (f"{name}: {fmt_money(row['final_equity'])}  "
             f"IRR {row['irr']*100:.1f}%  DD {row['max_drawdown']*100:.0f}%")
    ax.plot(eq.index, eq["equity"].clip(lower=1), linewidth=1.7, label=label, color=colors.get(name))
ax.set_yscale("log"); ax.set_title(r"Equity (\$1k/2wks total deposit)")
ax.set_ylabel(r"Bankroll (\$, log)"); ax.legend(fontsize=10); ax.grid(alpha=0.3, which="both")

ax = axes[1]
for name, (eq, cfs) in results.items():
    rmax = eq["equity"].cummax()
    dd = (eq["equity"] / rmax.replace(0, np.nan) - 1.0) * 100
    ax.plot(eq.index, dd, linewidth=1.5, label=name, color=colors.get(name))
ax.set_title("Drawdown over time (%)"); ax.legend(fontsize=10); ax.grid(alpha=0.3)
ax.axhline(0, color="k", lw=0.5)

plt.tight_layout()
out = r"C:\Users\iirya\leap_portfolio_v2.png"
plt.savefig(out, dpi=150)
print(f"\nSaved chart -> {out}")
