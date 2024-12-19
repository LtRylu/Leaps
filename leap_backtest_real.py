"""
LEAP backtest using REAL SPY options data (OptionsSPY.csv, 2010-2023).

For each (lifespan, moneyness):
  - On every buy day, pick the listed contract closest to target DTE and strike.
  - Buy at the C_ASK on that day.
  - One year later, sell the SAME contract (same expire_date+strike) at C_BID.
  - Two reinvest modes: FULL (spend all proceeds) and DRIP (1/26 of proceeds).
  - Plus $1k fresh capital every 2 weeks.

No Black-Scholes; uses observed market quotes throughout.
"""

import numpy as np, pandas as pd
from scipy.optimize import brentq
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False

CSV = r"C:\Users\iirya\OptionsSPY.csv"
INTERVAL_DAYS = 10            # ~2 weeks of trading days
HOLD_DAYS     = 252
DEPOSIT       = 1_000.0
MONEYNESS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
LIFESPANS = [1.0, 1.5, 2.0, 2.5, 3.0]   # years
DRIP_DENOM    = 4    # spend 1/DRIP_DENOM of accumulated proceeds per buy

# -------- load only needed columns --------
print("Loading OptionsSPY.csv (calls only)...")
cols = ["[QUOTE_DATE]", "[UNDERLYING_LAST]", "[EXPIRE_DATE]", "[DTE]",
        "[C_BID]", "[C_ASK]", "[STRIKE]"]
dtype = {"[UNDERLYING_LAST]": "float32", "[DTE]": "float32",
         "[C_BID]": "float32", "[C_ASK]": "float32", "[STRIKE]": "float32"}
df = pd.read_csv(CSV, usecols=cols, dtype=dtype,
                 parse_dates=["[QUOTE_DATE]", "[EXPIRE_DATE]"])
df.columns = ["quote_date", "spot", "expire_date", "dte", "bid", "ask", "strike"]
print(f"  rows: {len(df):,}")

# clean: drop rows with no bid/ask, sane bid<=ask, only LEAPs (>=270 DTE) for buy candidates
df = df[(df["bid"] >= 0) & (df["ask"] > 0) & (df["bid"] <= df["ask"])]
print(f"  after clean: {len(df):,}")
print(f"  date range: {df['quote_date'].min().date()} -> {df['quote_date'].max().date()}")

# unique trading days
trading_days = pd.DatetimeIndex(sorted(df["quote_date"].unique()))
print(f"  unique trading days: {len(trading_days)}")

# index by quote_date for fast lookup
df_by_date = {d: g.reset_index(drop=True) for d, g in df.groupby("quote_date", sort=False)}

# spot-only series
spot_series = df.groupby("quote_date")["spot"].first().sort_index()

# -------- helpers --------
def find_contract(quote_date, lifespan_years, moneyness):
    """Pick listed call closest to target (expire, strike). Returns row or None."""
    chain = df_by_date.get(quote_date)
    if chain is None or len(chain) == 0:
        return None
    target_dte = lifespan_years * 365.25
    # restrict to expirations within +/- 90 days of target, then pick nearest
    near_expire = chain[(chain["dte"] - target_dte).abs() <= 120]
    if len(near_expire) == 0:
        return None
    # pick the expiration closest to target
    chosen_dte = near_expire.iloc[(near_expire["dte"] - target_dte).abs().argmin()]["dte"]
    same_exp = chain[chain["dte"] == chosen_dte]
    spot = float(same_exp["spot"].iloc[0])
    target_K = spot * (1.0 + moneyness)
    pick = same_exp.iloc[(same_exp["strike"] - target_K).abs().argmin()]
    return pick

def lookup_contract(quote_date, expire_date, strike):
    """Find same contract on a future date.  Returns row or None."""
    chain = df_by_date.get(quote_date)
    if chain is None: return None
    sub = chain[(chain["expire_date"] == expire_date) &
                (np.isclose(chain["strike"], strike, atol=0.01))]
    if len(sub) == 0: return None
    return sub.iloc[0]

# -------- simulator --------
def simulate(kind, lifespan=None, moneyness=None, reinvest_mode="full"):
    cash = 0.0
    positions = []     # dicts with: sell_idx, kind, units, expire_date, strike, invested
    settled = []
    cashflows = []
    equity_log = []
    external_invested = 0.0

    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = set(range(0, last_buy_i + 1, INTERVAL_DAYS))

    for i in range(n):
        today = trading_days[i]

        # 1) settle today's maturities
        still = []
        for p in positions:
            if p["sell_idx"] == i:
                S_now = float(spot_series.iloc[i])
                if p["kind"] == "stock":
                    proceeds = p["units"] * S_now
                else:
                    row = lookup_contract(today, p["expire_date"], p["strike"])
                    if row is not None:
                        sell_px = float(row["bid"])      # sell at bid
                    else:
                        # contract gone (expired/illiquid) — settle at intrinsic
                        sell_px = max(S_now - p["strike"], 0.0)
                    proceeds = p["units"] * sell_px
                cash += proceeds
                settled.append({"buy_date": trading_days[p["buy_idx"]],
                                "sell_date": today,
                                "invested": p["invested"], "proceeds": proceeds,
                                "ret": proceeds / p["invested"] - 1.0})
            else:
                still.append(p)
        positions = still

        # 2) buy on buy days
        if i in buy_idxs:
            existing_cash = cash
            cash += DEPOSIT
            external_invested += DEPOSIT
            cashflows.append((today, -DEPOSIT))
            buy_size = cash if reinvest_mode == "full" else (DEPOSIT + existing_cash / DRIP_DENOM)

            if buy_size > 0:
                if kind == "stock":
                    S0 = float(spot_series.iloc[i])
                    units = buy_size / S0
                    positions.append({"buy_idx": i, "sell_idx": i + HOLD_DAYS,
                                      "kind": "stock", "units": units,
                                      "expire_date": None, "strike": None,
                                      "invested": buy_size})
                    cash -= buy_size
                else:
                    pick = find_contract(today, lifespan, moneyness)
                    if pick is not None and float(pick["ask"]) > 0:
                        ask = float(pick["ask"])
                        units = buy_size / ask
                        positions.append({"buy_idx": i, "sell_idx": i + HOLD_DAYS,
                                          "kind": "call", "units": units,
                                          "expire_date": pick["expire_date"],
                                          "strike": float(pick["strike"]),
                                          "invested": buy_size})
                        cash -= buy_size
                    # else: no contract found, buy_size stays in cash
                    elif reinvest_mode == "drip":
                        # already added DEPOSIT to cash; don't lose it
                        pass

        # 3) MTM equity log
        S_now = float(spot_series.iloc[i])
        mtm = 0.0
        for p in positions:
            if p["kind"] == "stock":
                mtm += p["units"] * S_now
            else:
                row = lookup_contract(today, p["expire_date"], p["strike"])
                if row is not None and float(row["bid"]) > 0:
                    mtm += p["units"] * float(row["bid"])
                else:
                    mtm += p["units"] * max(S_now - p["strike"], 0.0)
        equity_log.append((today, cash, mtm, cash + mtm))

    eq = pd.DataFrame(equity_log, columns=["date", "cash", "mtm", "equity"]).set_index("date")
    cashflows.append((trading_days[-1], eq["equity"].iloc[-1]))
    return eq, pd.DataFrame(settled), external_invested, cashflows

def xirr(cfs):
    if not cfs: return np.nan
    t0 = cfs[0][0]
    times = np.array([(c[0] - t0).days / 365.25 for c in cfs])
    amts  = np.array([c[1] for c in cfs])
    def npv(r): return np.sum(amts / (1 + r) ** times)
    try:
        return brentq(npv, -0.999, 100.0, maxiter=500)
    except Exception:
        return np.nan

# -------- run all --------
print("\nSimulating both modes (real options data)...")
results = {"full": {}, "drip": {}}
for mode in ("full", "drip"):
    print(f" mode = {mode}")
    results[mode]["STOCK"] = simulate("stock", reinvest_mode=mode)
    print("   STOCK done")
    for L in LIFESPANS:
        for m in MONEYNESS:
            name = f"L{L:.1f}_M{int(m*100):02d}"
            results[mode][name] = simulate("call", lifespan=L, moneyness=m, reinvest_mode=mode)
        print(f"   L={L:.1f} done")

# -------- summarize --------
def stats(name, eq, tr, ext, cfs):
    final = eq["equity"].iloc[-1]
    irr = xirr(cfs)
    rmax = eq["equity"].cummax().replace(0, np.nan)
    dd = (eq["equity"] / rmax - 1.0).min()
    if len(tr):
        winr = (tr["ret"] > 0).mean()
        wipe = (tr["ret"] < -0.8).mean()
    else:
        winr = wipe = np.nan
    return pd.Series({"final_equity": final, "external_in": ext,
                      "multiple": final / ext if ext > 0 else np.nan,
                      "irr": irr, "max_drawdown": dd,
                      "n_trades": len(tr), "win_rate": winr, "wipe>80%": wipe})

summaries, pivots = {}, {}
pd.set_option("display.float_format", lambda x: f"{x:>11,.3f}")
pd.set_option("display.width", 200)
for mode in ("full", "drip"):
    s = pd.DataFrame({k: stats(k, eq, tr, ext, cfs)
                      for k, (eq, tr, ext, cfs) in results[mode].items()}).T
    s = s.sort_values("irr", ascending=False)
    summaries[mode] = s
    print(f"\n=== mode = {mode!r} (real options data) ===")
    print(s.to_string())
    opt = s.drop(index=["STOCK"]).copy()
    opt["lifespan"]  = opt.index.str.extract(r"L(\d+\.\d+)")[0].astype(float).values
    opt["moneyness"] = opt.index.str.extract(r"M(\d+)")[0].astype(int).values
    pivots[mode] = {
        "irr": opt.pivot(index="lifespan", columns="moneyness", values="irr") * 100,
        "fin": opt.pivot(index="lifespan", columns="moneyness", values="final_equity"),
        "dd":  opt.pivot(index="lifespan", columns="moneyness", values="max_drawdown") * 100,
    }
    print(f"\nIRR % grid:")
    print(pivots[mode]["irr"].round(2).to_string())

# -------- plot --------
def fmt_money(x):
    if x is None or pd.isna(x): return "n/a"
    if x >= 1e9: return rf"\${x/1e9:.1f}B"
    if x >= 1e6: return rf"\${x/1e6:.2f}M"
    if x >= 1e3: return rf"\${x/1e3:.0f}k"
    return rf"\${x:.0f}"

fig, axes = plt.subplots(2, 3, figsize=(28, 16))

# (1) equity curves FULL mode
keys = ["STOCK", "L1.0_M00", "L2.0_M00", "L2.0_M20",
        "L3.0_M00", "L3.0_M15", "L3.0_M25", "L3.0_M30"]
ax = axes[0, 0]
for k in keys:
    if k in results["full"]:
        eq = results["full"][k][0]
        final = eq["equity"].iloc[-1]
        irr_v = summaries["full"].loc[k, "irr"] * 100
        ax.plot(eq.index, eq["equity"].clip(lower=1), linewidth=1.5,
                label=f"{k}: {fmt_money(final)}  ({irr_v:+.1f}%/yr)")
ax.set_yscale("log")
ax.set_title("Equity (FULL reinvest) — REAL options data")
ax.set_ylabel(r"Bankroll (\$, log)")
ax.legend(fontsize=10); ax.grid(alpha=0.3, which="both")

# heatmap helper
def draw_heatmap(ax, pir, pfin, stock_row, title):
    im = ax.imshow(pir.values, aspect="auto", cmap="RdYlGn",
                   vmin=-30, vmax=30, origin="lower")
    ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
    ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
    ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
    ax.set_title(rf"{title}  —  STOCK: {fmt_money(stock_row['final_equity'])} "
                 rf"({stock_row['irr']*100:.1f}%/yr)", fontsize=12)
    for i in range(pir.shape[0]):
        for j in range(pir.shape[1]):
            v = pir.values[i, j]; f = pfin.values[i, j]
            color = "black" if -10 < v < 20 else "white"
            ax.text(j, i - 0.20, fmt_money(f), ha="center", va="center",
                    fontsize=11, color=color, fontweight="bold")
            ax.text(j, i + 0.22, f"{v:+.1f}%/yr" if not pd.isna(v) else "n/a",
                    ha="center", va="center", fontsize=9, color=color)
    plt.colorbar(im, ax=ax, label="IRR %/yr")

draw_heatmap(axes[0, 1], pivots["full"]["irr"], pivots["full"]["fin"],
             summaries["full"].loc["STOCK"], "FULL reinvest")
draw_heatmap(axes[0, 2], pivots["drip"]["irr"], pivots["drip"]["fin"],
             summaries["drip"].loc["STOCK"], f"DRIP 1/{DRIP_DENOM}")

# (4) equity overlay full vs drip
ax = axes[1, 0]
for k in keys:
    if k in results["full"]:
        eq_f = results["full"][k][0]; eq_d = results["drip"][k][0]
        c = ax.plot(eq_f.index, eq_f["equity"].clip(lower=1), linewidth=1.4,
                    label=f"{k} full {fmt_money(eq_f['equity'].iloc[-1])}")[0].get_color()
        ax.plot(eq_d.index, eq_d["equity"].clip(lower=1), linewidth=1.2, ls="--", color=c,
                label=f"{k} drip {fmt_money(eq_d['equity'].iloc[-1])}")
ax.set_yscale("log")
ax.set_title("Equity overlay — solid = FULL, dashed = DRIP (real options)")
ax.set_ylabel(r"Bankroll (\$, log)"); ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3, which="both")

# (5) IRR delta
ax = axes[1, 1]
delta = pivots["drip"]["irr"] - pivots["full"]["irr"]
im = ax.imshow(delta.values, aspect="auto", cmap="PuOr", vmin=-15, vmax=15, origin="lower")
ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
ax.set_title("IRR delta (drip - full)")
for i in range(delta.shape[0]):
    for j in range(delta.shape[1]):
        v = delta.values[i, j]
        ax.text(j, i, f"{v:+.1f}" if not pd.isna(v) else "", ha="center", va="center",
                fontsize=12, fontweight="bold")
plt.colorbar(im, ax=ax)

# (6) drawdowns full mode
ax = axes[1, 2]
dd_full = pivots["full"]["dd"]; dd_drip = pivots["drip"]["dd"]
im = ax.imshow(dd_full.values, aspect="auto", cmap="Reds_r", vmin=-100, vmax=0, origin="lower")
ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
ax.set_title("Max drawdown FULL (and DRIP shown below)")
for i in range(dd_full.shape[0]):
    for j in range(dd_full.shape[1]):
        ax.text(j, i - 0.18, f"full:{dd_full.values[i,j]:.0f}%", ha="center", va="center",
                fontsize=10, color="white")
        ax.text(j, i + 0.20, f"drip:{dd_drip.values[i,j]:.0f}%", ha="center", va="center",
                fontsize=10, color="white", fontweight="bold")
plt.colorbar(im, ax=ax)

plt.tight_layout()
out = r"C:\Users\iirya\leap_backtest_real.png"
plt.savefig(out, dpi=150)
print(f"\nSaved chart -> {out}")
