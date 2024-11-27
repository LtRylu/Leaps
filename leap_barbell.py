"""
Stock + LEAP barbell with annual rebalance.
LEAP sleeve = blend_3 (2.5y ATM, 2.0y ATM, 1.0y/10% OTM) at their optimal denoms.
Stock sleeve = SPY, fully invested.
Compare different LEAP weights: 100%, 75%, 50%, 33%, 25%, 0% (pure stock).
Annual rebalance back to target weights.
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
REBAL_DAYS    = 252            # rebalance once a year

# blend_3 components: (lifespan, moneyness, denom)
BLEND_COMPONENTS = [(2.5, 0.00, 2), (2.0, 0.00, 6), (1.0, 0.10, 26)]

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

def simulate_barbell(leap_weight):
    """leap_weight in [0, 1].  stock_weight = 1 - leap_weight.
    Rebalance annually to target weights.
    Year 1: $1k per buy day from initial cash, split per weights into LEAP (across blend) and stock.
    Year 2+: drip on LEAP cash, full reinvest on stock cash.
    """
    n_comp = len(BLEND_COMPONENTS)
    cash_total = INITIAL_CASH
    # separate cash buckets per LEAP component + one stock bucket
    leap_states = [{"cash": 0.0, "positions": []} for _ in BLEND_COMPONENTS]
    stock_state  = {"cash": 0.0, "shares": 0.0}

    # initial allocation of $26k
    leap_init = INITIAL_CASH * leap_weight
    stock_init = INITIAL_CASH * (1.0 - leap_weight)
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
                    row = lookup_contract(today, p["expire_date"], p["strike"])
                    sell_px = float(row["bid"]) if row is not None else max(S_now - p["strike"], 0.0)
                    s["cash"] += p["units"] * sell_px
                else: still.append(p)
            s["positions"] = still

        # 2) buy step on buy days
        if i in buy_idxs:
            # year-1 ramp: take $1k from each sleeve in proportion to weight
            if buy_count < RAMP_BUYS:
                # year-1: spend $1k per buy day, split per weight
                # each LEAP component gets (leap_weight * 1k)/n_comp; stock gets (stock_weight * 1k)
                for s, comp in zip(leap_states, BLEND_COMPONENTS):
                    L, m, denom = comp
                    take = min(RAMP_SIZE * leap_weight / n_comp, s["cash"])
                    if take > 0:
                        pick = find_contract(today, L, m)
                        if pick is not None and float(pick["ask"]) > 0:
                            ask = float(pick["ask"])
                            s["positions"].append({
                                "buy_idx": i, "sell_idx": i + HOLD_DAYS,
                                "units": take / ask,
                                "expire_date": pick["expire_date"],
                                "strike": float(pick["strike"])
                            })
                            s["cash"] -= take
                # stock buy
                stock_take = min(RAMP_SIZE * (1.0 - leap_weight), stock_state["cash"])
                if stock_take > 0:
                    stock_state["shares"] += stock_take / S_now
                    stock_state["cash"]   -= stock_take
            else:
                # year-2+: drip per cell on LEAP, full reinvest on stock
                for s, comp in zip(leap_states, BLEND_COMPONENTS):
                    L, m, denom = comp
                    if s["cash"] > 0:
                        buy_size = s["cash"] / denom
                        if buy_size > 0:
                            pick = find_contract(today, L, m)
                            if pick is not None and float(pick["ask"]) > 0:
                                ask = float(pick["ask"])
                                s["positions"].append({
                                    "buy_idx": i, "sell_idx": i + HOLD_DAYS,
                                    "units": buy_size / ask,
                                    "expire_date": pick["expire_date"],
                                    "strike": float(pick["strike"])
                                })
                                s["cash"] -= buy_size
                # stock: reinvest any cash sitting
                if stock_state["cash"] > 0:
                    stock_state["shares"] += stock_state["cash"] / S_now
                    stock_state["cash"]    = 0.0
            buy_count += 1

        # 3) annual rebalance (after year 1, on rebal day)
        if buy_count > RAMP_BUYS and (i % REBAL_DAYS == 0):
            # compute current leap MTM and stock MTM
            leap_mtm = 0.0; leap_cash = 0.0
            for s in leap_states:
                mtm = 0.0
                for p in s["positions"]:
                    row = lookup_contract(today, p["expire_date"], p["strike"])
                    if row is not None and float(row["bid"]) > 0:
                        mtm += p["units"] * float(row["bid"])
                    else:
                        mtm += p["units"] * max(S_now - p["strike"], 0.0)
                leap_mtm += mtm
                leap_cash += s["cash"]
            stock_val = stock_state["cash"] + stock_state["shares"] * S_now
            total_val = leap_mtm + leap_cash + stock_val
            target_leap  = total_val * leap_weight
            target_stock = total_val * (1.0 - leap_weight)
            current_leap = leap_mtm + leap_cash
            # compute delta — only rebalance from cash (don't unwind options unnecessarily)
            # if leap is over-weight, move LEAP cash → stock
            # if stock is over-weight, move stock cash (or sell shares) → LEAP cash
            delta = current_leap - target_leap   # positive = LEAP too big
            if delta > 0 and leap_cash > 0:
                move = min(delta, leap_cash)
                # take from each LEAP component proportionally
                for s in leap_states:
                    take = move * (s["cash"] / leap_cash) if leap_cash > 0 else 0
                    s["cash"] -= take
                stock_state["shares"] += move / S_now
            elif delta < 0:
                # need more LEAP cash. take from stock by selling shares
                need = -delta
                stock_total = stock_state["cash"] + stock_state["shares"] * S_now
                give = min(need, stock_total)
                if stock_state["cash"] >= give:
                    stock_state["cash"] -= give
                else:
                    rem = give - stock_state["cash"]
                    stock_state["cash"] = 0
                    stock_state["shares"] -= rem / S_now
                # distribute to LEAP components equally
                for s in leap_states:
                    s["cash"] += give / n_comp

        # 4) total equity
        leap_mtm = 0.0; leap_cash = 0.0
        for s in leap_states:
            mtm = 0.0
            for p in s["positions"]:
                row = lookup_contract(today, p["expire_date"], p["strike"])
                if row is not None and float(row["bid"]) > 0:
                    mtm += p["units"] * float(row["bid"])
                else:
                    mtm += p["units"] * max(S_now - p["strike"], 0.0)
            leap_mtm += mtm; leap_cash += s["cash"]
        stock_val = stock_state["cash"] + stock_state["shares"] * S_now
        eq_log.append(leap_mtm + leap_cash + stock_val)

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

print("\nRunning barbell allocations...")
weights = [1.00, 0.75, 0.50, 0.33, 0.25, 0.10, 0.00]
results = {}
for w in weights:
    eq, cfs = simulate_barbell(w)
    irr = xirr(cfs)
    dd = (eq / eq.cummax() - 1.0).min()
    results[w] = (eq, irr, dd)
    print(f"  LEAP={int(w*100):3d}% / Stock={int((1-w)*100):3d}%: "
          f"final {fmt_money(eq.iloc[-1])}  IRR {irr*100:.1f}%  DD {dd*100:.0f}%")

# summary
summary = pd.DataFrame({
    f"LEAP {int(w*100)}%": {
        "Final $": fmt_money(eq.iloc[-1]),
        "IRR %": f"{irr*100:.2f}",
        "Max DD %": f"{dd*100:.1f}",
        "DD/IRR ratio": f"{abs(dd*100/(irr*100)):.2f}" if irr > 0 else "n/a",
    } for w, (eq, irr, dd) in results.items()
}).T
print("\n=== Barbell summary ===")
print(summary.to_string())

# plot
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(weights)))
ax = axes[0]
for (w, (eq, irr, dd)), c in zip(results.items(), colors):
    label = f"LEAP {int(w*100)}%/Stock {int((1-w)*100)}%: {fmt_money(eq.iloc[-1])} IRR {irr*100:.1f}% DD {dd*100:.0f}%"
    ax.plot(eq.index, eq, linewidth=1.6, label=label, color=c)
ax.set_yscale("log")
ax.set_title(r"Barbell equity curves (\$26k initial, annual rebalance)")
ax.set_ylabel(r"Bankroll (\$, log)")
ax.legend(fontsize=10, loc="upper left"); ax.grid(alpha=0.3, which="both")

ax = axes[1]
for (w, (eq, irr, dd)), c in zip(results.items(), colors):
    rmax = eq.cummax()
    dd_curve = (eq / rmax - 1.0) * 100
    ax.plot(eq.index, dd_curve, linewidth=1.4, label=f"LEAP {int(w*100)}%", color=c)
ax.set_title("Drawdown over time (%)")
ax.set_ylabel("Drawdown %"); ax.legend(fontsize=10); ax.grid(alpha=0.3)
ax.axhline(0, color="k", lw=0.5)

plt.tight_layout()
out = r"C:\Users\iirya\leap_barbell.png"
plt.savefig(out, dpi=150)
print(f"\nSaved chart -> {out}")
