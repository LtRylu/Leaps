"""
$26k upfront (the entire external capital).
Year 1: spend exactly $1k per buy from the initial cash pile.
Year 2+: each buy = current cash / optimal_denom (pure drip from proceeds).
Total portfolio = cash + MTM of open positions.
"""
import numpy as np, pandas as pd
from scipy.optimize import brentq
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False

CSV = r"C:\Users\iirya\OptionsSPY.csv"
INTERVAL_DAYS = 10; HOLD_DAYS = 252
INITIAL_CASH  = 26_000.0
RAMP_BUYS     = 26                # year-1 fixed $1k buys
RAMP_SIZE     = 1_000.0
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
    cash = INITIAL_CASH
    positions = []; eq_log = []
    cashflows = [(trading_days[0], -INITIAL_CASH)]
    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = list(range(0, last_buy_i + 1, INTERVAL_DAYS))
    buy_set = set(buy_idxs)
    buy_count = 0
    for i in range(n):
        today = trading_days[i]
        # settle
        still = []
        for p in positions:
            if p["sell_idx"] == i:
                S_now = float(spot_series.iloc[i])
                row = lookup_contract(today, p["expire_date"], p["strike"])
                sell_px = float(row["bid"]) if row is not None else max(S_now - p["strike"], 0.0)
                cash += p["units"] * sell_px
            else: still.append(p)
        positions = still
        # buy: $1k from cash for year 1, then drip
        if i in buy_set and cash > 0:
            if buy_count < RAMP_BUYS:
                buy_size = min(RAMP_SIZE, cash)
            else:
                buy_size = cash / denom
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
        # MTM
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
    cash = INITIAL_CASH; positions = []; eq_log = []
    cashflows = [(trading_days[0], -INITIAL_CASH)]
    n = len(trading_days)
    buy_idxs = set(range(0, n - HOLD_DAYS, INTERVAL_DAYS))
    for i in range(n):
        today = trading_days[i]; S_now = float(spot_series.iloc[i])
        still = []
        for p in positions:
            if p["sell_idx"] == i: cash += p["units"] * S_now
            else: still.append(p)
        positions = still
        if i in buy_idxs and cash > 0:
            buy = min(RAMP_SIZE, cash)
            positions.append({"sell_idx": i + HOLD_DAYS, "units": buy / S_now})
            cash -= buy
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
    if x is None or pd.isna(x): return "n/a"
    if x >= 1e9: return rf"\${x/1e9:.2f}B"
    if x >= 1e6: return rf"\${x/1e6:.2f}M"
    if x >= 1e3: return rf"\${x/1e3:.0f}k"
    return rf"\${x:.0f}"

print("Stock control...")
stock_eq, stock_cfs = simulate_stock()
stock_irr = xirr(stock_cfs)
stock_dd = (stock_eq / stock_eq.cummax() - 1.0).min()
print(f"  STOCK: {fmt_money(stock_eq.iloc[-1])} IRR {stock_irr*100:.1f}% DD {stock_dd*100:.1f}%")

print("Running 35 cells...")
curves = {}; records = []
for L in LIFESPANS:
    for m in MONEYNESS:
        d = int(SELF_DENOMS.loc[L, m])
        eq, cfs = simulate(L, m, d)
        irr = xirr(cfs)
        dd = (eq / eq.cummax() - 1.0).min()
        curves[(L, m)] = (eq, irr, dd, d)
        records.append({"lifespan": L, "moneyness": m, "denom": d,
                        "final": eq.iloc[-1], "irr": irr, "max_dd": dd,
                        "min_eq": eq.min()})
    print(f"  L={L:.1f} done")

R = pd.DataFrame(records)
irr_p = R.pivot(index="lifespan", columns="moneyness", values="irr") * 100
fin_p = R.pivot(index="lifespan", columns="moneyness", values="final")
dd_p  = R.pivot(index="lifespan", columns="moneyness", values="max_dd") * 100
min_p = R.pivot(index="lifespan", columns="moneyness", values="min_eq")

pd.set_option("display.float_format", lambda x: f"{x:>9,.1f}")
pd.set_option("display.width", 200)
print("\n=== IRR % ===");        print(irr_p.round(2).to_string())
print("\n=== Max DD % ===");     print(dd_p.round(1).to_string())
print("\n=== Final $ ===");      print(fin_p.round(0).to_string())
print("\n=== Min equity $ ===") ;print(min_p.round(0).to_string())
print(f"\nSTOCK: {fmt_money(stock_eq.iloc[-1])} IRR {stock_irr*100:.1f}% DD {stock_dd*100:.1f}%")

# heatmap
fig, ax = plt.subplots(figsize=(15, 10))
im = ax.imshow(irr_p.values, aspect="auto", cmap="RdYlGn", vmin=-15, vmax=30, origin="lower")
ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
ax.set_title(rf"\$26k upfront, \$1k/2wks year 1 then drip-only  -  STOCK: "
             rf"{fmt_money(stock_eq.iloc[-1])} {stock_irr*100:.1f}%/yr DD {stock_dd*100:.0f}%",
             fontsize=12)
for i in range(irr_p.shape[0]):
    for j in range(irr_p.shape[1]):
        irr = irr_p.values[i, j]; fin = fin_p.values[i, j]; dd = dd_p.values[i, j]
        color = "black" if -10 < irr < 20 else "white"
        ax.text(j, i - 0.27, fmt_money(fin), ha="center", va="center",
                fontsize=10, color=color, fontweight="bold")
        ax.text(j, i - 0.05, f"{irr:+.1f}%/yr", ha="center", va="center", fontsize=9, color=color)
        ax.text(j, i + 0.20, f"DD {dd:.0f}%", ha="center", va="center",
                fontsize=10, color=color, fontweight="bold")
plt.colorbar(im, ax=ax, label="IRR %/yr")
plt.tight_layout()
plt.savefig(r"C:\Users\iirya\leap_proper_heatmap.png", dpi=150)
print("\nSaved heatmap -> C:\\Users\\iirya\\leap_proper_heatmap.png")

# 5x7 equity grid - linear scale, per-subplot tight y-limits
fig, axes = plt.subplots(len(LIFESPANS), len(MONEYNESS), figsize=(28, 18), sharex=True)
def k(x):
    if abs(x) >= 1e6: return f"${x/1e6:.1f}M"
    if abs(x) >= 1e3: return f"${x/1e3:.0f}k"
    return f"${x:.0f}"
for i, L in enumerate(LIFESPANS):
    for j, m in enumerate(MONEYNESS):
        ax = axes[len(LIFESPANS) - 1 - i, j]
        eq, irr, dd, d = curves[(L, m)]
        ax.plot(eq.index, eq, color="C0", linewidth=1.6, label="strategy")
        ax.plot(stock_eq.index, stock_eq, color="grey", linewidth=1.1, ls="--", label="stock")
        ax.axhline(INITIAL_CASH, color="k", lw=0.6, ls=":", label="$26k start")
        # tight y range to the strategy's own min/max with a small pad
        ymin = max(0, min(eq.min(), stock_eq.min()) * 0.95)
        ymax = max(eq.max(), stock_eq.max(), INITIAL_CASH) * 1.05
        ax.set_ylim(ymin, ymax)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: k(v)))
        ax.set_title(f"{L:.1f}y / {int(m*100)}% OTM (drip 1/{d})\n"
                     f"{fmt_money(eq.iloc[-1])} IRR {irr*100:.1f}% DD {dd*100:.0f}%",
                     fontsize=10)
        ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=9, loc="upper left")
plt.suptitle(r"\$26k initial, \$1k/buy year 1, drip-only after  (linear, per-cell scaled)",
             fontsize=13)
plt.tight_layout()
plt.savefig(r"C:\Users\iirya\leap_proper_grid.png", dpi=140)
print("Saved grid    -> C:\\Users\\iirya\\leap_proper_grid.png")
