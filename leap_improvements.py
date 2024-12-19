"""
Test all improvements to the LEAP DD/IRR tradeoff.

Strategies:
  baseline       — blend_3 LEAP-only (2.5y/2.0y ATM + 1.0y/10% OTM, optimal denoms)
  trend          — baseline but skip buys when SPY < 200dMA
  iv_sizing      — baseline but halve buy when option IV > 80th pct of trailing 252d history
  puts           — baseline + buy 1y 10% OTM SPY puts at 5% of LEAP buy size
  half_stock     — baseline LEAPs at 50% of capital, stock at 50%, annual rebalance
  combined       — trend + iv_sizing + puts + 50% stock
  stock_only     — pure SPY for reference
"""
import numpy as np, pandas as pd
from collections import deque
from scipy.optimize import brentq
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False

CSV = r"C:\Users\iirya\OptionsSPY.csv"
INTERVAL_DAYS = 10; HOLD_DAYS = 252
INITIAL_CASH  = 26_000.0
RAMP_BUYS     = 26
RAMP_SIZE     = 1_000.0
REBAL_DAYS    = 252
TREND_WINDOW  = 200       # 200-day MA on SPY
IV_LOOKBACK   = 26        # ~1 year of buys
IV_HIGH_PCT   = 0.80
IV_HALVE_MULT = 0.50
PUT_FRACTION  = 0.05      # 5% of each LEAP buy goes into a protective put
PUT_MONEYNESS = -0.10     # 10% OTM put (strike = spot * 0.9)
PUT_LIFESPAN  = 1.0       # 1y put

BLEND_COMPONENTS = [(2.5, 0.00, 2), (2.0, 0.00, 6), (1.0, 0.10, 26)]

print("Loading OptionsSPY.csv with put data...")
cols = ["[QUOTE_DATE]", "[UNDERLYING_LAST]", "[EXPIRE_DATE]", "[DTE]",
        "[C_BID]", "[C_ASK]", "[STRIKE]", "[C_IV]", "[P_BID]", "[P_ASK]"]
df = pd.read_csv(CSV, usecols=cols, parse_dates=["[QUOTE_DATE]", "[EXPIRE_DATE]"], low_memory=False)
rename_map = {"[QUOTE_DATE]": "quote_date", "[UNDERLYING_LAST]": "spot",
              "[EXPIRE_DATE]": "expire_date", "[DTE]": "dte",
              "[C_BID]": "c_bid", "[C_ASK]": "c_ask", "[STRIKE]": "strike",
              "[C_IV]": "c_iv", "[P_BID]": "p_bid", "[P_ASK]": "p_ask"}
df = df.rename(columns=rename_map)
for c in ["spot", "dte", "c_bid", "c_ask", "strike", "c_iv", "p_bid", "p_ask"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df[(df["c_bid"] >= 0) & (df["c_ask"] > 0) & (df["c_bid"] <= df["c_ask"])]
print(f"  rows: {len(df):,}")

trading_days = pd.DatetimeIndex(sorted(df["quote_date"].unique()))
df_by_date = {d: g.reset_index(drop=True) for d, g in df.groupby("quote_date", sort=False)}
spot_series = df.groupby("quote_date")["spot"].first().sort_index()
ma200 = spot_series.rolling(TREND_WINDOW, min_periods=TREND_WINDOW).mean()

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

def find_put(quote_date, lifespan_years, moneyness):
    """moneyness < 0 for OTM put. Returns row of chosen put."""
    chain = df_by_date.get(quote_date)
    if chain is None or len(chain) == 0: return None
    target = lifespan_years * 365.25
    near = chain[(chain["dte"] - target).abs() <= 120]
    if len(near) == 0: return None
    chosen_dte = near.iloc[(near["dte"] - target).abs().argmin()]["dte"]
    same_exp = chain[chain["dte"] == chosen_dte]
    spot = float(same_exp["spot"].iloc[0])
    target_K = spot * (1.0 + moneyness)   # negative -> below spot
    same_exp_put = same_exp[(same_exp["p_ask"] > 0)]
    if len(same_exp_put) == 0: return None
    return same_exp_put.iloc[(same_exp_put["strike"] - target_K).abs().argmin()]

def simulate(use_trend=False, use_iv=False, use_puts=False, stock_weight=0.0):
    """Generic simulator. Always uses blend_3 LEAP allocation for the LEAP sleeve."""
    n_comp = len(BLEND_COMPONENTS)
    leap_states = [{"cash": 0.0, "positions": [], "iv_history": deque(maxlen=IV_LOOKBACK)}
                   for _ in BLEND_COMPONENTS]
    put_state = {"positions": []}        # puts held in their own bucket but cash mingled with LEAPs
    stock_state = {"cash": 0.0, "shares": 0.0}

    leap_init = INITIAL_CASH * (1.0 - stock_weight)
    stock_init = INITIAL_CASH * stock_weight
    for s in leap_states:
        s["cash"] = leap_init / n_comp
    stock_state["cash"] = stock_init

    eq_log = []
    cashflows = [(trading_days[0], -INITIAL_CASH)]
    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = set(range(0, last_buy_i + 1, INTERVAL_DAYS))
    buy_count = 0

    for i in range(n):
        today = trading_days[i]
        S_now = float(spot_series.iloc[i])

        # 1) settle LEAP maturities
        for s in leap_states:
            still = []
            for p in s["positions"]:
                if p["sell_idx"] == i:
                    row = lookup_call(today, p["expire_date"], p["strike"])
                    sell_px = float(row["c_bid"]) if row is not None else max(S_now - p["strike"], 0.0)
                    s["cash"] += p["units"] * sell_px
                else: still.append(p)
            s["positions"] = still
        # 1b) settle puts (return to first leap state's cash for simplicity)
        still = []
        for p in put_state["positions"]:
            if p["sell_idx"] == i:
                row = lookup_call(today, p["expire_date"], p["strike"])  # same lookup works
                if row is not None and not pd.isna(row["p_bid"]):
                    sell_px = float(row["p_bid"])
                else:
                    sell_px = max(p["strike"] - S_now, 0.0)
                # spread put proceeds equally across leap states
                share = p["units"] * sell_px / n_comp
                for s in leap_states: s["cash"] += share
            else: still.append(p)
        put_state["positions"] = still

        # 2) buy step
        if i in buy_idxs:
            # trend filter
            trend_ok = True
            if use_trend and not pd.isna(ma200.iloc[i]):
                trend_ok = S_now >= float(ma200.iloc[i])

            # year-1 ramp vs drip
            year_one = (buy_count < RAMP_BUYS)

            if year_one:
                per_leap_budget = RAMP_SIZE * (1.0 - stock_weight) / n_comp
                stock_budget    = RAMP_SIZE * stock_weight
            else:
                per_leap_budget = None    # use drip
                stock_budget = stock_state["cash"]   # full reinvest

            # buy LEAPs (per component) — only if trend ok
            total_leap_spent = 0.0
            for s, comp in zip(leap_states, BLEND_COMPONENTS):
                L, m, denom = comp
                if year_one:
                    raw_size = min(per_leap_budget, s["cash"]) if trend_ok else 0.0
                else:
                    raw_size = (s["cash"] / denom) if (trend_ok and s["cash"] > 0) else 0.0

                if raw_size <= 0: continue
                pick = find_call(today, L, m)
                if pick is None or float(pick["c_ask"]) <= 0: continue
                ask = float(pick["c_ask"]); iv = float(pick["c_iv"])

                # IV-aware sizing
                size_mult = 1.0
                if use_iv and len(s["iv_history"]) >= 8 and not pd.isna(iv):
                    hist = np.array([h for h in s["iv_history"] if not np.isnan(h)])
                    if len(hist) >= 8:
                        pct = (hist < iv).mean()
                        if pct > IV_HIGH_PCT:
                            size_mult = IV_HALVE_MULT
                if not pd.isna(iv): s["iv_history"].append(iv)

                buy_size = raw_size * size_mult
                if buy_size <= 0: continue
                units = buy_size / ask
                s["positions"].append({
                    "buy_idx": i, "sell_idx": i + HOLD_DAYS,
                    "units": units, "expire_date": pick["expire_date"],
                    "strike": float(pick["strike"])
                })
                s["cash"] -= buy_size
                total_leap_spent += buy_size

            # protective puts: spend PUT_FRACTION of LEAP-spent on a put
            if use_puts and total_leap_spent > 0:
                put_budget = total_leap_spent * PUT_FRACTION
                # take put_budget from leap states pro-rata
                taken = 0.0
                for s in leap_states:
                    take = put_budget * (s["cash"] / sum(ss["cash"] for ss in leap_states)) \
                           if sum(ss["cash"] for ss in leap_states) > 0 else 0
                    take = min(take, s["cash"])
                    s["cash"] -= take
                    taken += take
                if taken > 0:
                    pick = find_put(today, PUT_LIFESPAN, PUT_MONEYNESS)
                    if pick is not None and not pd.isna(pick["p_ask"]) and float(pick["p_ask"]) > 0:
                        units = taken / float(pick["p_ask"])
                        put_state["positions"].append({
                            "buy_idx": i, "sell_idx": i + HOLD_DAYS,
                            "units": units, "expire_date": pick["expire_date"],
                            "strike": float(pick["strike"])
                        })
                    else:
                        # refund if no put available
                        for s in leap_states: s["cash"] += taken / n_comp

            # stock buy
            if year_one:
                take = min(stock_budget, stock_state["cash"])
            else:
                take = stock_state["cash"]
            if take > 0 and stock_weight > 0:
                stock_state["shares"] += take / S_now
                stock_state["cash"]   -= take

            buy_count += 1

        # 3) annual rebalance (after year 1)
        if stock_weight > 0 and buy_count > RAMP_BUYS and (i % REBAL_DAYS == 0):
            # MTM
            leap_mtm = 0.0; leap_cash_total = 0.0
            for s in leap_states:
                mtm = 0.0
                for p in s["positions"]:
                    row = lookup_call(today, p["expire_date"], p["strike"])
                    if row is not None and float(row["c_bid"]) > 0:
                        mtm += p["units"] * float(row["c_bid"])
                    else:
                        mtm += p["units"] * max(S_now - p["strike"], 0.0)
                leap_mtm += mtm
                leap_cash_total += s["cash"]
            put_mtm = 0.0
            for p in put_state["positions"]:
                row = lookup_call(today, p["expire_date"], p["strike"])
                if row is not None and not pd.isna(row["p_bid"]):
                    put_mtm += p["units"] * float(row["p_bid"])
                else:
                    put_mtm += p["units"] * max(p["strike"] - S_now, 0.0)
            stock_val = stock_state["cash"] + stock_state["shares"] * S_now
            total = leap_mtm + leap_cash_total + put_mtm + stock_val
            target_leap = total * (1.0 - stock_weight)
            current_leap = leap_mtm + leap_cash_total + put_mtm
            delta = current_leap - target_leap
            if delta > 0 and leap_cash_total > 0:
                move = min(delta, leap_cash_total)
                for s in leap_states:
                    take = move * (s["cash"] / leap_cash_total) if leap_cash_total > 0 else 0
                    s["cash"] -= take
                stock_state["shares"] += move / S_now
            elif delta < 0:
                need = -delta
                stock_total = stock_state["cash"] + stock_state["shares"] * S_now
                give = min(need, stock_total)
                if stock_state["cash"] >= give:
                    stock_state["cash"] -= give
                else:
                    rem = give - stock_state["cash"]
                    stock_state["cash"] = 0
                    stock_state["shares"] -= rem / S_now
                for s in leap_states:
                    s["cash"] += give / n_comp

        # 4) total equity
        leap_mtm = 0.0; leap_cash = 0.0
        for s in leap_states:
            mtm = 0.0
            for p in s["positions"]:
                row = lookup_call(today, p["expire_date"], p["strike"])
                if row is not None and float(row["c_bid"]) > 0:
                    mtm += p["units"] * float(row["c_bid"])
                else:
                    mtm += p["units"] * max(S_now - p["strike"], 0.0)
            leap_mtm += mtm; leap_cash += s["cash"]
        put_mtm = 0.0
        for p in put_state["positions"]:
            row = lookup_call(today, p["expire_date"], p["strike"])
            if row is not None and not pd.isna(row["p_bid"]):
                put_mtm += p["units"] * float(row["p_bid"])
            else:
                put_mtm += p["units"] * max(p["strike"] - S_now, 0.0)
        stock_val = stock_state["cash"] + stock_state["shares"] * S_now
        eq_log.append(leap_cash + leap_mtm + put_mtm + stock_val)

    eq = pd.Series(eq_log, index=trading_days)
    cashflows.append((trading_days[-1], eq.iloc[-1]))
    return eq, cashflows

def simulate_stock_only():
    cash = INITIAL_CASH; shares = 0.0; eq_log = []
    cashflows = [(trading_days[0], -INITIAL_CASH)]
    n = len(trading_days)
    buy_idxs = set(range(0, n - HOLD_DAYS, INTERVAL_DAYS))
    buy_count = 0
    for i in range(n):
        today = trading_days[i]; S_now = float(spot_series.iloc[i])
        if i in buy_idxs:
            if buy_count < RAMP_BUYS:
                take = min(RAMP_SIZE, cash)
            else:
                take = cash
            if take > 0:
                shares += take / S_now; cash -= take
            buy_count += 1
        eq_log.append(cash + shares * S_now)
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

print("\nRunning all variants...")
runs = [
    ("baseline_blend",  dict()),
    ("trend",           dict(use_trend=True)),
    ("iv_sizing",       dict(use_iv=True)),
    ("puts_5pct",       dict(use_puts=True)),
    ("half_stock",      dict(stock_weight=0.5)),
    ("trend+iv",        dict(use_trend=True, use_iv=True)),
    ("trend+puts",      dict(use_trend=True, use_puts=True)),
    ("trend+stock",     dict(use_trend=True, stock_weight=0.5)),
    ("all_combined",    dict(use_trend=True, use_iv=True, use_puts=True, stock_weight=0.5)),
]
results = {}
for name, kwargs in runs:
    print(f"  {name}...")
    eq, cfs = simulate(**kwargs)
    irr = xirr(cfs); dd = (eq / eq.cummax() - 1.0).min()
    results[name] = (eq, irr, dd)
print("  stock_only...")
seq, scfs = simulate_stock_only()
results["stock_only"] = (seq, xirr(scfs), (seq/seq.cummax()-1).min())

summary = pd.DataFrame({
    name: {
        "Final $": fmt_money(eq.iloc[-1]),
        "IRR %": f"{irr*100:.2f}",
        "Max DD %": f"{dd*100:.1f}",
        "DD/IRR": f"{abs(dd*100/(irr*100)):.2f}" if irr > 0 else "n/a",
    } for name, (eq, irr, dd) in results.items()
}).T
pd.set_option("display.width", 200)
print("\n=== Improvements summary ===")
print(summary.to_string())

# plot
fig, axes = plt.subplots(1, 2, figsize=(22, 9))
colors = plt.cm.tab10.colors

ax = axes[0]
for idx, (name, (eq, irr, dd)) in enumerate(results.items()):
    label = f"{name}: {fmt_money(eq.iloc[-1])} IRR {irr*100:.1f}% DD {dd*100:.0f}%"
    ax.plot(eq.index, eq, linewidth=1.7, label=label, color=colors[idx % len(colors)])
ax.set_yscale("log")
ax.set_title("Equity curves: improvements layered on baseline blend_3")
ax.set_ylabel(r"Bankroll (\$, log)")
ax.legend(fontsize=10, loc="upper left"); ax.grid(alpha=0.3, which="both")

ax = axes[1]
for idx, (name, (eq, irr, dd)) in enumerate(results.items()):
    rmax = eq.cummax()
    dd_curve = (eq / rmax - 1.0) * 100
    ax.plot(eq.index, dd_curve, linewidth=1.4, label=name, color=colors[idx % len(colors)])
ax.set_title("Drawdown over time (%)")
ax.set_ylabel("DD %"); ax.legend(fontsize=10); ax.grid(alpha=0.3)
ax.axhline(0, color="k", lw=0.5)

plt.tight_layout()
out = r"C:\Users\iirya\leap_improvements.png"
plt.savefig(out, dpi=150)
print(f"\nSaved chart -> {out}")
