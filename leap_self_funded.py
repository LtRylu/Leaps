"""
Sanity check: deposit $1k/2wks for ONLY the first year (26 buys, $26k total).
After year 1, no more external capital — pure drip reinvest of proceeds.
Each cell runs at its sweep-optimal denom.
"""
import numpy as np, pandas as pd
from scipy.optimize import brentq
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False

CSV = r"C:\Users\iirya\OptionsSPY.csv"
INTERVAL_DAYS = 10
HOLD_DAYS     = 252
DEPOSIT       = 1_000.0
RAMP_BUYS     = 26      # only first 26 buys are external; year 2+ is self-funded
MONEYNESS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
LIFESPANS = [1.0, 1.5, 2.0, 2.5, 3.0]

# optimal denoms from prior sweep (with continuous DCA)
OPTIMAL_DENOMS = pd.DataFrame({
    0.00: [18, 6, 6, 2, 4],
    0.05: [26, 12, 6, 2, 4],
    0.10: [26, 18, 12, 3, 4],
    0.15: [40, 26, 18, 12, 6],
    0.20: [40, 40, 26, 1, 6],
    0.25: [60, 40, 26, 26, 6],
    0.30: [100, 60, 40, 40, 8],
}, index=LIFESPANS)
OPTIMAL_DENOMS.columns.name = "moneyness"
OPTIMAL_DENOMS.index.name = "lifespan"

# -------- load --------
print("Loading OptionsSPY.csv...")
cols = ["[QUOTE_DATE]", "[UNDERLYING_LAST]", "[EXPIRE_DATE]", "[DTE]",
        "[C_BID]", "[C_ASK]", "[STRIKE]"]
df = pd.read_csv(CSV, usecols=cols, parse_dates=["[QUOTE_DATE]", "[EXPIRE_DATE]"], low_memory=False)
rename_map = {"[QUOTE_DATE]": "quote_date", "[UNDERLYING_LAST]": "spot",
              "[EXPIRE_DATE]": "expire_date", "[DTE]": "dte",
              "[C_BID]": "bid", "[C_ASK]": "ask", "[STRIKE]": "strike"}
df = df.rename(columns=rename_map)
for c in ["spot", "dte", "bid", "ask", "strike"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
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

def simulate(lifespan, moneyness, denom, ramp_buys=RAMP_BUYS):
    cash = 0.0
    positions = []
    cashflows = []
    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = list(range(0, last_buy_i + 1, INTERVAL_DAYS))
    buy_set = set(buy_idxs)
    buy_count = 0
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
            else:
                still.append(p)
        positions = still

        # buy
        if i in buy_set:
            existing_cash = cash
            if buy_count < ramp_buys:
                cash += DEPOSIT
                cashflows.append((today, -DEPOSIT))
            buy_size = (DEPOSIT if buy_count < ramp_buys else 0) + existing_cash / denom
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
    return final_equity, cashflows

def xirr(cfs):
    t0 = cfs[0][0]
    times = np.array([(c[0] - t0).days / 365.25 for c in cfs])
    amts = np.array([c[1] for c in cfs])
    def npv(r): return np.sum(amts / (1 + r) ** times)
    try: return brentq(npv, -0.999, 100.0, maxiter=500)
    except Exception: return np.nan

# stock baseline (also self-funded after year 1)
print("\nRunning stock control...")
def simulate_stock(ramp_buys=RAMP_BUYS):
    cash = 0.0; positions = []; cashflows = []
    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = list(range(0, last_buy_i + 1, INTERVAL_DAYS))
    buy_set = set(buy_idxs); buy_count = 0
    for i in range(n):
        today = trading_days[i]; S_now = float(spot_series.iloc[i])
        still = []
        for p in positions:
            if p["sell_idx"] == i: cash += p["units"] * S_now
            else: still.append(p)
        positions = still
        if i in buy_set:
            if buy_count < ramp_buys:
                cash += DEPOSIT
                cashflows.append((today, -DEPOSIT))
            buy = cash; units = buy / S_now if S_now > 0 else 0
            if units > 0:
                positions.append({"sell_idx": i + HOLD_DAYS, "units": units})
                cash -= buy
            buy_count += 1
        if i == n - 1:
            mtm = sum(p["units"] * S_now for p in positions)
            cashflows.append((today, cash + mtm))
            return cash + mtm, cashflows
stock_final, stock_cfs = simulate_stock()
stock_irr = xirr(stock_cfs)
print(f"  STOCK self-funded: ${stock_final:,.0f}  IRR {stock_irr*100:.2f}%")

# -------- run all cells at their optimal denom --------
print("\nRunning each cell at its sweep-optimal denom (self-funded after year 1)...")
records = []
for L in LIFESPANS:
    for m in MONEYNESS:
        d = int(OPTIMAL_DENOMS.loc[L, m])
        final, cfs = simulate(L, m, d)
        irr = xirr(cfs)
        records.append({"lifespan": L, "moneyness": m, "denom": d,
                        "final": final, "irr": irr})
    print(f"  L={L:.1f} done")

R = pd.DataFrame(records)

# also load prior sweep (continuous DCA) for comparison
prior = pd.read_csv(r"C:\Users\iirya\leap_drip_sweep.csv")
prior["moneyness"] = prior["moneyness"].round(2)
prior_best = prior.loc[prior.groupby(["lifespan", "moneyness"])["irr"].idxmax()].reset_index(drop=True)

R["dca_irr"] = R.apply(lambda r: prior_best[(prior_best["lifespan"] == r["lifespan"]) &
                                            (np.isclose(prior_best["moneyness"], r["moneyness"]))]["irr"].iloc[0],
                       axis=1)
R["dca_final"] = R.apply(lambda r: prior_best[(prior_best["lifespan"] == r["lifespan"]) &
                                              (np.isclose(prior_best["moneyness"], r["moneyness"]))]["final"].iloc[0],
                         axis=1)

self_irr   = R.pivot(index="lifespan", columns="moneyness", values="irr")   * 100
self_final = R.pivot(index="lifespan", columns="moneyness", values="final")
dca_irr    = R.pivot(index="lifespan", columns="moneyness", values="dca_irr") * 100
dca_final  = R.pivot(index="lifespan", columns="moneyness", values="dca_final")
delta_irr  = self_irr - dca_irr

pd.set_option("display.float_format", lambda x: f"{x:>9,.2f}")
pd.set_option("display.width", 200)
print(f"\nSelf-funded (after $26k year-1 ramp, drip = optimal-denom):")
print("\nSelf-funded IRR % grid:")
print(self_irr.round(2).to_string())
print(f"\nFinal $ on $26k external:")
print(self_final.round(0).to_string())
print(f"\nIRR delta (self-funded - continuous DCA):")
print(delta_irr.round(2).to_string())
print(f"\nSTOCK self-funded: IRR {stock_irr*100:.2f}%, final ${stock_final:,.0f}")

# -------- plots --------
def fmt_money(x):
    if pd.isna(x): return "n/a"
    if x >= 1e9: return rf"\${x/1e9:.2f}B"
    if x >= 1e6: return rf"\${x/1e6:.2f}M"
    if x >= 1e3: return rf"\${x/1e3:.0f}k"
    return rf"\${x:.0f}"

fig, axes = plt.subplots(1, 3, figsize=(28, 9))

def heat(ax, irr_p, fin_p, title):
    im = ax.imshow(irr_p.values, aspect="auto", cmap="RdYlGn", vmin=-30, vmax=30, origin="lower")
    ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
    ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
    ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
    ax.set_title(title, fontsize=12)
    for i in range(irr_p.shape[0]):
        for j in range(irr_p.shape[1]):
            v = irr_p.values[i, j]; f = fin_p.values[i, j]
            color = "black" if -10 < v < 20 else "white"
            ax.text(j, i - 0.20, fmt_money(f), ha="center", va="center",
                    fontsize=10, color=color, fontweight="bold")
            ax.text(j, i + 0.22, f"{v:+.1f}%/yr", ha="center", va="center", fontsize=9, color=color)
    plt.colorbar(im, ax=ax)

heat(axes[0], dca_irr, dca_final, f"Continuous DCA (\\$1k/2wks for 14yrs = \\$325k)\n"
                                  f"STOCK ref: 9.4%/yr, \\$671k")
heat(axes[1], self_irr, self_final, f"Self-funded (\\$1k/2wks for year 1 only = \\$26k)\n"
                                    f"STOCK ref: {stock_irr*100:.1f}%/yr, {fmt_money(stock_final)}")

# delta heatmap
ax = axes[2]
im = ax.imshow(delta_irr.values, aspect="auto", cmap="PuOr", vmin=-15, vmax=15, origin="lower")
ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
ax.set_title("IRR delta: self-funded - continuous DCA  (negative = DCA was helping)")
for i in range(delta_irr.shape[0]):
    for j in range(delta_irr.shape[1]):
        v = delta_irr.values[i, j]
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=12, fontweight="bold")
plt.colorbar(im, ax=ax)

plt.tight_layout()
out = r"C:\Users\iirya\leap_self_funded.png"
plt.savefig(out, dpi=150)
print(f"\nSaved chart -> {out}")
