"""
Drip-rate sweep: for each (lifespan, moneyness), find the bet-sizing fraction
1/denom that maximizes IRR.  Real options data, $1k/2wk perpetual deposit.

denom=1 is equivalent to FULL reinvest. denom large means most cash sits idle.
"""
import numpy as np, pandas as pd
from scipy.optimize import brentq
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False

CSV = r"C:\Users\iirya\OptionsSPY.csv"
INTERVAL_DAYS = 10
HOLD_DAYS     = 252
DEPOSIT       = 1_000.0
MONEYNESS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
LIFESPANS = [1.0, 1.5, 2.0, 2.5, 3.0]
DENOMS    = [1, 2, 3, 4, 6, 8, 12, 18, 26, 40, 60, 100]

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
print(f"  rows: {len(df):,}, dates {df['quote_date'].min().date()} -> {df['quote_date'].max().date()}")

trading_days = pd.DatetimeIndex(sorted(df["quote_date"].unique()))
df_by_date = {d: g.reset_index(drop=True) for d, g in df.groupby("quote_date", sort=False)}
spot_series = df.groupby("quote_date")["spot"].first().sort_index()

# -------- contract lookup --------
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
    if len(sub) == 0: return None
    return sub.iloc[0]

# -------- simulator (denom-parameterized) --------
def simulate(lifespan, moneyness, denom):
    cash = 0.0
    positions = []
    settled_count = 0
    cashflows = []
    external_invested = 0.0
    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = set(range(0, last_buy_i + 1, INTERVAL_DAYS))
    final_equity = 0.0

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
                settled_count += 1
            else:
                still.append(p)
        positions = still

        # buy
        if i in buy_idxs:
            existing_cash = cash
            cash += DEPOSIT
            external_invested += DEPOSIT
            cashflows.append((today, -DEPOSIT))
            buy_size = DEPOSIT + existing_cash / denom
            if buy_size > cash:
                buy_size = cash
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

        # final equity
        if i == n - 1:
            S_now = float(spot_series.iloc[i])
            mtm = 0.0
            for p in positions:
                row = lookup_contract(today, p["expire_date"], p["strike"])
                if row is not None and float(row["bid"]) > 0:
                    mtm += p["units"] * float(row["bid"])
                else:
                    mtm += p["units"] * max(S_now - p["strike"], 0.0)
            final_equity = cash + mtm

    cashflows.append((trading_days[-1], final_equity))
    return final_equity, external_invested, cashflows, settled_count

def xirr(cfs):
    if not cfs: return np.nan
    t0 = cfs[0][0]
    times = np.array([(c[0] - t0).days / 365.25 for c in cfs])
    amts = np.array([c[1] for c in cfs])
    def npv(r): return np.sum(amts / (1 + r) ** times)
    try:
        return brentq(npv, -0.999, 100.0, maxiter=500)
    except Exception:
        return np.nan

# -------- sweep --------
print(f"\nSweeping {len(LIFESPANS)} x {len(MONEYNESS)} x {len(DENOMS)} = "
      f"{len(LIFESPANS)*len(MONEYNESS)*len(DENOMS)} sims ...")
records = []
for L in LIFESPANS:
    for m in MONEYNESS:
        for d in DENOMS:
            final, ext, cfs, n_tr = simulate(L, m, d)
            irr = xirr(cfs)
            records.append({"lifespan": L, "moneyness": m, "denom": d,
                            "final": final, "ext": ext, "irr": irr, "n_trades": n_tr})
        print(f"  L={L:.1f} m={int(m*100):02d}% done")

R = pd.DataFrame(records)

# -------- best denom per cell --------
best = R.loc[R.groupby(["lifespan", "moneyness"])["irr"].idxmax()].reset_index(drop=True)
best_irr   = best.pivot(index="lifespan", columns="moneyness", values="irr") * 100
best_denom = best.pivot(index="lifespan", columns="moneyness", values="denom")
best_final = best.pivot(index="lifespan", columns="moneyness", values="final")

pd.set_option("display.float_format", lambda x: f"{x:>9.2f}")
pd.set_option("display.width", 200)
print("\n=== BEST IRR % per cell (after sweeping denom) ===")
print(best_irr.round(2).to_string())
print("\n=== BEST denom per cell (smaller = bet bigger) ===")
print(best_denom.to_string())
print("\n=== BEST final $ per cell ===")
print(best_final.round(0).to_string())

# also show full IRR-by-denom for inspection
irr_by_denom = R.pivot_table(index=["lifespan", "moneyness"], columns="denom", values="irr") * 100
print("\n=== IRR % heatmap (rows=cell, cols=denom) ===")
print(irr_by_denom.round(2).to_string())

R.to_csv(r"C:\Users\iirya\leap_drip_sweep.csv", index=False)

# -------- plots --------
def fmt_money(x):
    if pd.isna(x): return "n/a"
    if x >= 1e9: return rf"\${x/1e9:.1f}B"
    if x >= 1e6: return rf"\${x/1e6:.2f}M"
    if x >= 1e3: return rf"\${x/1e3:.0f}k"
    return rf"\${x:.0f}"

fig, axes = plt.subplots(2, 2, figsize=(22, 16))

# (1) Optimal denom heatmap
ax = axes[0, 0]
im = ax.imshow(best_denom.values, aspect="auto", cmap="viridis_r",
               norm=plt.matplotlib.colors.LogNorm(vmin=1, vmax=100), origin="lower")
ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
ax.set_title("Optimal drip denominator (smaller = bet bigger; 1 = FULL)")
for i in range(best_denom.shape[0]):
    for j in range(best_denom.shape[1]):
        d = int(best_denom.values[i, j])
        ax.text(j, i, f"1/{d}", ha="center", va="center",
                fontsize=14, color="white" if d > 8 else "black", fontweight="bold")
plt.colorbar(im, ax=ax, label="denom (log)")

# (2) Best IRR + final $ heatmap
ax = axes[0, 1]
im = ax.imshow(best_irr.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=30, origin="lower")
ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
ax.set_title("Best IRR + final $ at optimal denom (real options 2010-2023)")
for i in range(best_irr.shape[0]):
    for j in range(best_irr.shape[1]):
        irr = best_irr.values[i, j]; fin = best_final.values[i, j]
        d = int(best_denom.values[i, j])
        color = "black" if 5 < irr < 25 else "white"
        ax.text(j, i - 0.22, fmt_money(fin), ha="center", va="center",
                fontsize=11, color=color, fontweight="bold")
        ax.text(j, i + 0.04, f"{irr:+.1f}%/yr", ha="center", va="center",
                fontsize=10, color=color)
        ax.text(j, i + 0.27, f"(1/{d})", ha="center", va="center",
                fontsize=9, color=color)
plt.colorbar(im, ax=ax)

# (3) IRR vs denom for selected (lifespan, moneyness)
ax = axes[1, 0]
selected = [(1.0, 0.05), (1.0, 0.10), (1.5, 0.05), (2.0, 0.00), (2.5, 0.00), (3.0, 0.05)]
for L, m in selected:
    sub = R[(R["lifespan"] == L) & (R["moneyness"] == m)].sort_values("denom")
    ax.plot(sub["denom"], sub["irr"] * 100, marker="o",
            label=f"{L:.1f}y / {int(m*100)}% OTM")
ax.set_xscale("log")
ax.set_xticks(DENOMS); ax.set_xticklabels(DENOMS, rotation=0)
ax.set_xlabel("Drip denominator (log) — 1 = FULL")
ax.set_ylabel("IRR (%/yr)")
ax.set_title("IRR vs bet-sizing for representative strategies")
ax.legend(fontsize=10); ax.grid(alpha=0.3, which="both")
ax.axhline(0, color="k", lw=0.5)

# (4) IRR delta: best - FULL
full_irr = R[R["denom"] == 1].pivot(index="lifespan", columns="moneyness", values="irr") * 100
delta_pivot = best_irr - full_irr
ax = axes[1, 1]
im = ax.imshow(delta_pivot.values, aspect="auto", cmap="Greens", vmin=0, vmax=80, origin="lower")
ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
ax.set_title("IRR improvement from optimal sizing vs FULL (pts/yr)")
for i in range(delta_pivot.shape[0]):
    for j in range(delta_pivot.shape[1]):
        v = delta_pivot.values[i, j]
        ax.text(j, i, f"+{v:.1f}", ha="center", va="center", fontsize=12, fontweight="bold",
                color="white" if v > 40 else "black")
plt.colorbar(im, ax=ax)

plt.tight_layout()
out = r"C:\Users\iirya\leap_drip_sweep.png"
plt.savefig(out, dpi=150)
print(f"\nSaved chart -> {out}")
print("Saved data  -> C:\\Users\\iirya\\leap_drip_sweep.csv")
