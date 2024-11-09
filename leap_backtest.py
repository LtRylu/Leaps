"""
LEAP backtest — perpetual DCA + reinvested proceeds.

Every 2 weeks: deposit $1,000 fresh capital AND collect any proceeds from
LEAPs maturing that period; buy a new LEAP sized to (deposit + proceeds).
External capital is added on every buy day for the entire backtest, so
short-LEAP strategies can recover from a year-1 wipeout.

Same mechanic for the STOCK control, so it's apples-to-apples.

Pricing: BSM with continuous dividend yield. IV proxy = VIX/100.
"""

import numpy as np, pandas as pd, yfinance as yf
from scipy.stats import norm
import matplotlib.pyplot as plt

START = "2000-01-01"
END   = "2025-12-31"
INTERVAL_DAYS = 10
HOLD_DAYS     = 252
DEPOSIT       = 1_000.0     # fresh capital added every 2 weeks, forever
RISK_FREE = 0.025
DIV_YIELD = 0.0   # Adj Close already includes reinvested dividends
# Bid/ask: BS price is mid; buy at ask = mid*(1+HALF), sell at bid = mid*(1-HALF).
# Round-trip cost ~ 2*HALF * premium.  HALF=0.0275 -> 5.5% round-trip drag.
BID_ASK_HALF = 0.0275
MONEYNESS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
LIFESPANS = [1.0, 1.5, 2.0, 2.5, 3.0]   # headline lifespan (years)
# Real option life = headline + this buffer, so a "1y" LEAP is bought with
# 1y+1wk to expiry and sold at the 1y hold mark with 1 week of time value left.
SELL_BUFFER_Y = 1.0 / 52.0    # ~1 calendar week

print("Downloading SPY and ^VIX...")
spy = yf.download("SPY", start=START, end=END, auto_adjust=False, progress=False)
vix = yf.download("^VIX", start=START, end=END, auto_adjust=False, progress=False)
df = pd.concat([spy["Adj Close"].squeeze().rename("spy"),
                vix["Close"].squeeze().rename("vix")], axis=1).dropna()
print(f"Data: {df.index[0].date()} -> {df.index[-1].date()}, {len(df)} days")

def bs_call(S, K, T, r, q, sigma):
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def simulate(kind, lifespan=None, moneyness=None, reinvest_mode="full"):
    """Perpetual $1k DCA + reinvest proceeds.
    reinvest_mode='full' : spend all cash on hand each buy.
    reinvest_mode='drip' : buy_size = $1k + (existing cash)/26 — slow drip of accumulated proceeds.
    """
    cash = 0.0
    positions = []
    settled = []
    equity_log = []
    cashflows = []  # (date_idx, +/- amount) — negative = external deposit
    n = len(df)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = list(range(0, last_buy_i + 1, INTERVAL_DAYS))
    buy_set = set(buy_idxs)
    external_invested = 0.0

    for i in range(n):
        # 1) settle today's maturities
        still = []
        for p in positions:
            if p["sell_idx"] == i:
                ST = float(df["spy"].iloc[i])
                if p["kind"] == "stock":
                    proceeds = p["units"] * ST
                else:
                    ivT = float(df["vix"].iloc[i]) / 100.0
                    # actual life = headline + buffer; we sold after 1y, so:
                    T_rem = (p["lifespan"] + SELL_BUFFER_Y) - 1.0
                    mid = bs_call(ST, p["K"], T=T_rem, r=RISK_FREE, q=DIV_YIELD, sigma=ivT)
                    bid = mid * (1.0 - BID_ASK_HALF)   # sell at bid
                    proceeds = p["units"] * bid
                cash += proceeds
                settled.append({"buy_idx": p["buy_idx"], "sell_idx": i,
                                "invested": p["invested"], "proceeds": proceeds,
                                "ret": proceeds / p["invested"] - 1.0})
            else:
                still.append(p)
        positions = still

        # 2) buy on buy days: deposit $1k, then size by reinvest_mode
        if i in buy_set:
            existing_cash = cash      # accumulated proceeds before today's deposit
            cash += DEPOSIT
            external_invested += DEPOSIT
            cashflows.append((df.index[i], -DEPOSIT))
            if reinvest_mode == "full":
                buy_size = cash
            else:  # "drip": $1k deposit + 1/26 of the proceeds pile
                buy_size = DEPOSIT + existing_cash / 26.0
            if buy_size > 0:
                S0 = float(df["spy"].iloc[i])
                iv0 = float(df["vix"].iloc[i]) / 100.0
                if kind == "stock":
                    units = buy_size / S0
                    positions.append({"buy_idx": i, "sell_idx": i + HOLD_DAYS,
                                      "kind": "stock", "units": units,
                                      "S0": S0, "K": None, "lifespan": None,
                                      "invested": buy_size})
                    cash -= buy_size
                else:
                    K = S0 * (1.0 + moneyness)
                    # actual option life = headline + buffer
                    mid = bs_call(S0, K, T=lifespan + SELL_BUFFER_Y,
                                  r=RISK_FREE, q=DIV_YIELD, sigma=iv0)
                    ask = mid * (1.0 + BID_ASK_HALF)   # buy at ask
                    if ask > 0:
                        units = buy_size / ask
                        premium = ask
                        positions.append({"buy_idx": i, "sell_idx": i + HOLD_DAYS,
                                          "kind": "call", "units": units,
                                          "S0": S0, "K": K, "lifespan": lifespan,
                                          "invested": buy_size})
                        cash -= buy_size

        # 3) MTM equity log
        S_now = float(df["spy"].iloc[i])
        iv_now = float(df["vix"].iloc[i]) / 100.0
        mtm = 0.0
        for p in positions:
            if p["kind"] == "stock":
                mtm += p["units"] * S_now
            else:
                T_rem = (p["lifespan"] + SELL_BUFFER_Y) - (i - p["buy_idx"]) / 252.0
                mid_now = (max(S_now - p["K"], 0.0) if T_rem <= 0 else
                           bs_call(S_now, p["K"], T=T_rem, r=RISK_FREE, q=DIV_YIELD, sigma=iv_now))
                mtm += p["units"] * mid_now * (1.0 - BID_ASK_HALF)   # liquidation @ bid
        equity_log.append((df.index[i], cash, mtm, cash + mtm))

    eq = pd.DataFrame(equity_log, columns=["date", "cash", "mtm", "equity"]).set_index("date")
    tr = pd.DataFrame(settled)
    # cashflows for IRR: deposits negative, terminal equity positive
    cashflows.append((df.index[-1], eq["equity"].iloc[-1]))
    return eq, tr, external_invested, cashflows

print("\nSimulating both modes...")
results = {"full": {}, "drip": {}}
for mode in ("full", "drip"):
    print(f" mode = {mode}")
    results[mode]["STOCK"] = simulate("stock", reinvest_mode=mode)
    for L in LIFESPANS:
        for m in MONEYNESS:
            name = f"L{L:.1f}_M{int(m*100):02d}"
            results[mode][name] = simulate("call", lifespan=L, moneyness=m, reinvest_mode=mode)
        print(f"  L={L:.1f} done")

# -------- IRR (money-weighted return) on irregular cashflows --------
from scipy.optimize import brentq
def xirr(cfs):
    """cfs: list of (date, amount). Returns annualized IRR."""
    if not cfs: return np.nan
    t0 = cfs[0][0]
    times = np.array([(c[0] - t0).days / 365.25 for c in cfs])  # calendar years
    amts = np.array([c[1] for c in cfs])
    def npv(r):
        return np.sum(amts / (1 + r) ** times)
    try:
        return brentq(npv, -0.999, 100.0, maxiter=500)
    except Exception:
        return np.nan

def stratstats(name, eq, tr, ext, cfs):
    final = eq["equity"].iloc[-1]
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    irr = xirr(cfs)
    rmax = eq["equity"].cummax()
    dd = (eq["equity"] / rmax.replace(0, np.nan) - 1.0).min()
    if len(tr):
        winr = (tr["ret"] > 0).mean()
        wipe = (tr["ret"] < -0.8).mean()
    else:
        winr = wipe = np.nan
    return pd.Series({"final_equity": final, "external_in": ext,
                      "multiple": final / ext, "irr_annualized": irr,
                      "max_drawdown": dd, "n_trades": len(tr),
                      "win_rate": winr, "wipe>80%": wipe})

summaries = {}
for mode in ("full", "drip"):
    s = pd.DataFrame({k: stratstats(k, eq, tr, ext, cfs)
                      for k, (eq, tr, ext, cfs) in results[mode].items()}).T
    summaries[mode] = s.sort_values("irr_annualized", ascending=False)

pd.set_option("display.float_format", lambda x: f"{x:>12,.3f}")
pd.set_option("display.width", 200)

opt_pivots = {}
for mode in ("full", "drip"):
    s = summaries[mode]
    print(f"\n=== mode = {mode!r} ===")
    print(s.to_string())
    opt = s.drop(index=["STOCK"]).copy()
    opt["lifespan"]  = opt.index.str.extract(r"L(\d+\.\d+)")[0].astype(float).values
    opt["moneyness"] = opt.index.str.extract(r"M(\d+)")[0].astype(int).values
    opt_pivots[mode] = {
        "irr":  opt.pivot(index="lifespan", columns="moneyness", values="irr_annualized") * 100,
        "fin":  opt.pivot(index="lifespan", columns="moneyness", values="final_equity"),
        "dd":   opt.pivot(index="lifespan", columns="moneyness", values="max_drawdown") * 100,
        "mult": opt.pivot(index="lifespan", columns="moneyness", values="multiple"),
    }
    print(f"\nSTOCK: final ${s.loc['STOCK','final_equity']:,.0f}, "
          f"IRR {s.loc['STOCK','irr_annualized']*100:.2f}%, "
          f"max DD {s.loc['STOCK','max_drawdown']*100:.1f}%")
    print("IRR % heatmap:")
    print(opt_pivots[mode]["irr"].round(2).to_string())

# convenience: keep prior names for plot block compatibility
summary    = summaries["full"]
irr_pivot  = opt_pivots["full"]["irr"]
fin_pivot  = opt_pivots["full"]["fin"]
dd_pivot   = opt_pivots["full"]["dd"]

# -------- plots --------
plt.rcParams["axes.formatter.use_mathtext"] = False
plt.rcParams["text.usetex"] = False

def fmt_money(x):
    # escape $ so matplotlib doesn't enter math mode
    if x >= 1e9:  return rf"\${x/1e9:.1f}B"
    if x >= 1e6:  return rf"\${x/1e6:.1f}M"
    if x >= 1e3:  return rf"\${x/1e3:.0f}k"
    return rf"\${x:.0f}"

fin_pivot = opt.pivot(index="lifespan", columns="moneyness", values="final_equity")

fig, axes = plt.subplots(2, 3, figsize=(28, 16))

# (1) equity curves: best-of each mode + stock
keys_to_plot = ["STOCK", "L1.0_M00", "L2.0_M00", "L2.0_M20",
                "L3.0_M00", "L3.0_M15", "L3.0_M25", "L3.0_M30"]
ax = axes[0, 0]
for k in keys_to_plot:
    if k in results["full"]:
        eq = results["full"][k][0]
        final = eq["equity"].iloc[-1]
        irr = summaries["full"].loc[k, "irr_annualized"] * 100
        label = f"{k}: {fmt_money(final)}  ({irr:+.1f}%/yr)"
        ax.plot(eq.index, eq["equity"].clip(lower=1), label=label, linewidth=1.6)
ax.set_yscale("log")
ax.set_title(r"Equity curve — \$1k/2wks DCA + reinvest LEAP proceeds  (\$629k deposited total)")
ax.set_ylabel(r"Total bankroll (\$, log)")
ax.legend(fontsize=11, loc="upper left"); ax.grid(alpha=0.3, which="both")

# (2) heatmap for FULL reinvest
def draw_heatmap(ax, irr_p, fin_p, stock_row, title_suffix):
    im = ax.imshow(irr_p.values, aspect="auto", cmap="RdYlGn",
                   vmin=-30, vmax=30, origin="lower")
    ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
    ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
    ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
    ax.set_title(rf"{title_suffix}  —  STOCK: {fmt_money(stock_row['final_equity'])} "
                 rf"({stock_row['irr_annualized']*100:.1f}%/yr)", fontsize=12)
    for i in range(irr_p.shape[0]):
        for j in range(irr_p.shape[1]):
            irr = irr_p.values[i, j]
            fin = fin_p.values[i, j]
            color = "black" if -10 < irr < 20 else "white"
            ax.text(j, i - 0.20, fmt_money(fin), ha="center", va="center",
                    fontsize=11, color=color, fontweight="bold")
            ax.text(j, i + 0.22, f"{irr:+.1f}%/yr", ha="center", va="center",
                    fontsize=9, color=color)
    plt.colorbar(im, ax=ax, label="IRR %/yr")

draw_heatmap(axes[0, 1], opt_pivots["full"]["irr"], opt_pivots["full"]["fin"],
             summaries["full"].loc["STOCK"], "FULL reinvest (spend all proceeds)")
draw_heatmap(axes[0, 2], opt_pivots["drip"]["irr"], opt_pivots["drip"]["fin"],
             summaries["drip"].loc["STOCK"], "DRIP reinvest (1/26 of proceeds pile)")

# (3) FULL vs DRIP overlay equity curves for the same key strategies
ax = axes[1, 0]
for k in keys_to_plot:
    if k in results["full"]:
        eq_f = results["full"][k][0]; eq_d = results["drip"][k][0]
        col = ax.plot(eq_f.index, eq_f["equity"].clip(lower=1), linewidth=1.4,
                      label=f"{k} full {fmt_money(eq_f['equity'].iloc[-1])}")[0].get_color()
        ax.plot(eq_d.index, eq_d["equity"].clip(lower=1), linewidth=1.2, ls="--", color=col,
                label=f"{k} drip {fmt_money(eq_d['equity'].iloc[-1])}")
ax.set_yscale("log")
ax.set_title("Equity: solid = FULL reinvest, dashed = DRIP (1/26)")
ax.set_ylabel(r"Bankroll (\$, log)")
ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3, which="both")

# (4) IRR delta heatmap (drip - full)
ax = axes[1, 1]
delta = (opt_pivots["drip"]["irr"] - opt_pivots["full"]["irr"])
im = ax.imshow(delta.values, aspect="auto", cmap="PuOr",
               vmin=-15, vmax=15, origin="lower")
ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
ax.set_title("IRR delta (drip − full), pts/yr  (positive = drip is better)")
for i in range(delta.shape[0]):
    for j in range(delta.shape[1]):
        v = delta.values[i, j]
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center",
                fontsize=12, color="black", fontweight="bold")
plt.colorbar(im, ax=ax)

# (5) max drawdown for FULL mode
ax = axes[1, 2]
dd_full = opt_pivots["full"]["dd"]; dd_drip = opt_pivots["drip"]["dd"]
im = ax.imshow(dd_drip.values, aspect="auto", cmap="Reds_r",
               vmin=-100, vmax=0, origin="lower")
ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
ax.set_title("Max drawdown DRIP mode (%)  —  shown for both modes in cells")
for i in range(dd_drip.shape[0]):
    for j in range(dd_drip.shape[1]):
        ax.text(j, i - 0.18, f"full:{dd_full.values[i,j]:.0f}%", ha="center", va="center",
                fontsize=10, color="white")
        ax.text(j, i + 0.20, f"drip:{dd_drip.values[i,j]:.0f}%", ha="center", va="center",
                fontsize=10, color="white", fontweight="bold")
plt.colorbar(im, ax=ax)

plt.tight_layout()
out = r"C:\Users\iirya\leap_backtest.png"
plt.savefig(out, dpi=150)
print(f"\nSaved chart -> {out}")

eq_combined = pd.concat(
    {f"{m}_{k}": results[m][k][0]["equity"] for m in results for k in results[m]}, axis=1)
eq_combined.to_csv(r"C:\Users\iirya\leap_equity.csv")
print("Saved equity curves -> C:\\Users\\iirya\\leap_equity.csv")
