"""
Re-sweep denoms in SELF-FUNDED mode (deposits only year 1).
Find the truly optimal bet size when the strategy has no DCA backstop.
"""
import numpy as np, pandas as pd
from scipy.optimize import brentq
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False

CSV = r"C:\Users\iirya\OptionsSPY.csv"
INTERVAL_DAYS = 10
HOLD_DAYS     = 252
DEPOSIT       = 1_000.0
RAMP_BUYS     = 26
MONEYNESS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
LIFESPANS = [1.0, 1.5, 2.0, 2.5, 3.0]
DENOMS    = [1, 2, 3, 4, 6, 8, 12, 18, 26, 40, 60, 100, 150]

print("Loading OptionsSPY.csv...")
cols = ["[QUOTE_DATE]", "[UNDERLYING_LAST]", "[EXPIRE_DATE]", "[DTE]",
        "[C_BID]", "[C_ASK]", "[STRIKE]"]
df = pd.read_csv(CSV, usecols=cols, parse_dates=["[QUOTE_DATE]", "[EXPIRE_DATE]"], low_memory=False)
df = df.rename(columns={"[QUOTE_DATE]": "quote_date", "[UNDERLYING_LAST]": "spot",
                        "[EXPIRE_DATE]": "expire_date", "[DTE]": "dte",
                        "[C_BID]": "bid", "[C_ASK]": "ask", "[STRIKE]": "strike"})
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

def simulate(lifespan, moneyness, denom):
    cash = 0.0; positions = []; cashflows = []
    n = len(trading_days)
    last_buy_i = n - HOLD_DAYS - 1
    buy_idxs = set(range(0, last_buy_i + 1, INTERVAL_DAYS))
    buy_count = 0
    for i in range(n):
        today = trading_days[i]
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
        if i in buy_idxs:
            existing_cash = cash
            if buy_count < RAMP_BUYS:
                cash += DEPOSIT
                cashflows.append((today, -DEPOSIT))
            buy_size = (DEPOSIT if buy_count < RAMP_BUYS else 0) + existing_cash / denom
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
        if i == n - 1:
            S_now = float(spot_series.iloc[i])
            mtm = 0.0
            for p in positions:
                row = lookup_contract(today, p["expire_date"], p["strike"])
                if row is not None and float(row["bid"]) > 0:
                    mtm += p["units"] * float(row["bid"])
                else:
                    mtm += p["units"] * max(S_now - p["strike"], 0.0)
            cashflows.append((today, cash + mtm))
            return cash + mtm, cashflows

def xirr(cfs):
    t0 = cfs[0][0]
    times = np.array([(c[0] - t0).days / 365.25 for c in cfs])
    amts = np.array([c[1] for c in cfs])
    def npv(r): return np.sum(amts / (1 + r) ** times)
    try: return brentq(npv, -0.999, 100.0, maxiter=500)
    except Exception: return np.nan

print(f"\nSweeping {len(LIFESPANS)*len(MONEYNESS)*len(DENOMS)} sims (self-funded)...")
records = []
for L in LIFESPANS:
    for m in MONEYNESS:
        for d in DENOMS:
            final, cfs = simulate(L, m, d)
            irr = xirr(cfs)
            records.append({"lifespan": L, "moneyness": m, "denom": d,
                            "final": final, "irr": irr})
        print(f"  L={L:.1f} m={int(m*100):02d}% done")

R = pd.DataFrame(records)
best = R.loc[R.groupby(["lifespan", "moneyness"])["irr"].idxmax()].reset_index(drop=True)
best_irr   = best.pivot(index="lifespan", columns="moneyness", values="irr") * 100
best_denom = best.pivot(index="lifespan", columns="moneyness", values="denom")
best_final = best.pivot(index="lifespan", columns="moneyness", values="final")

# load prior DCA sweep
prior = pd.read_csv(r"C:\Users\iirya\leap_drip_sweep.csv")
prior["moneyness"] = prior["moneyness"].round(2)
prior_best = prior.loc[prior.groupby(["lifespan", "moneyness"])["irr"].idxmax()].reset_index(drop=True)
dca_irr   = prior_best.pivot(index="lifespan", columns="moneyness", values="irr") * 100
dca_denom = prior_best.pivot(index="lifespan", columns="moneyness", values="denom")
dca_final = prior_best.pivot(index="lifespan", columns="moneyness", values="final")

pd.set_option("display.float_format", lambda x: f"{x:>9,.2f}")
pd.set_option("display.width", 200)
print("\n=== SELF-FUNDED best IRR % ===")
print(best_irr.round(2).to_string())
print("\n=== SELF-FUNDED optimal denom ===")
print(best_denom.to_string())
print("\n=== Continuous-DCA best IRR % (for comparison) ===")
print(dca_irr.round(2).to_string())
print("\n=== Continuous-DCA optimal denom ===")
print(dca_denom.to_string())
print("\n=== Denom shift: self-funded - DCA (positive = need MORE smoothing) ===")
print((best_denom - dca_denom).to_string())

R.to_csv(r"C:\Users\iirya\leap_self_funded_sweep.csv", index=False)

def fmt_money(x):
    if pd.isna(x): return "n/a"
    if x >= 1e9: return rf"\${x/1e9:.2f}B"
    if x >= 1e6: return rf"\${x/1e6:.2f}M"
    if x >= 1e3: return rf"\${x/1e3:.0f}k"
    return rf"\${x:.0f}"

fig, axes = plt.subplots(2, 2, figsize=(22, 16))

def heat(ax, irr_p, fin_p, denom_p, title, vmin=-30, vmax=30):
    im = ax.imshow(irr_p.values, aspect="auto", cmap="RdYlGn", vmin=vmin, vmax=vmax, origin="lower")
    ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
    ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
    ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
    ax.set_title(title, fontsize=12)
    for i in range(irr_p.shape[0]):
        for j in range(irr_p.shape[1]):
            v = irr_p.values[i, j]; f = fin_p.values[i, j]; d = int(denom_p.values[i, j])
            color = "black" if -10 < v < 20 else "white"
            ax.text(j, i - 0.22, fmt_money(f), ha="center", va="center",
                    fontsize=11, color=color, fontweight="bold")
            ax.text(j, i + 0.04, f"{v:+.1f}%/yr", ha="center", va="center", fontsize=9, color=color)
            ax.text(j, i + 0.27, f"(1/{d})", ha="center", va="center", fontsize=9, color=color)
    plt.colorbar(im, ax=ax, label="IRR %/yr")

heat(axes[0, 0], dca_irr, dca_final, dca_denom,
     r"Continuous DCA  (\$325k deposited)")
heat(axes[0, 1], best_irr, best_final, best_denom,
     r"Self-funded  (\$26k year-1, then no deposits)")

# delta IRR
ax = axes[1, 0]
delta_irr = best_irr - dca_irr
im = ax.imshow(delta_irr.values, aspect="auto", cmap="PuOr", vmin=-15, vmax=15, origin="lower")
ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
ax.set_title("IRR delta: self-funded - continuous DCA  (negative = DCA was real edge)")
for i in range(delta_irr.shape[0]):
    for j in range(delta_irr.shape[1]):
        v = delta_irr.values[i, j]
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=12, fontweight="bold")
plt.colorbar(im, ax=ax)

# denom shift
ax = axes[1, 1]
shift = best_denom - dca_denom
im = ax.imshow(shift.values, aspect="auto", cmap="Blues", vmin=0, vmax=80, origin="lower")
ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
ax.set_title("Optimal denom shift: self-funded - DCA  (positive = need smaller bets)")
for i in range(shift.shape[0]):
    for j in range(shift.shape[1]):
        v = shift.values[i, j]
        ax.text(j, i - 0.18, f"{int(dca_denom.values[i,j])} -> {int(best_denom.values[i,j])}",
                ha="center", va="center", fontsize=10)
        ax.text(j, i + 0.20, f"{v:+.0f}", ha="center", va="center", fontsize=12, fontweight="bold")
plt.colorbar(im, ax=ax)

plt.tight_layout()
out = r"C:\Users\iirya\leap_self_funded_sweep.png"
plt.savefig(out, dpi=150)
print(f"\nSaved chart -> {out}")
