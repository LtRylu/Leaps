"""Recompute max DD ignoring the early bankroll-ramp period."""
import numpy as np, pandas as pd
from scipy.optimize import brentq
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False

CSV = r"C:\Users\iirya\OptionsSPY.csv"
INTERVAL_DAYS = 10; HOLD_DAYS = 252; DEPOSIT = 1_000.0; RAMP_BUYS = 26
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
    cash = 0.0; positions = []; eq_log = []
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
            else: still.append(p)
        positions = still
        if i in buy_idxs:
            existing_cash = cash
            if buy_count < RAMP_BUYS: cash += DEPOSIT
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
        S_now = float(spot_series.iloc[i])
        mtm = 0.0
        for p in positions:
            row = lookup_contract(today, p["expire_date"], p["strike"])
            if row is not None and float(row["bid"]) > 0:
                mtm += p["units"] * float(row["bid"])
            else:
                mtm += p["units"] * max(S_now - p["strike"], 0.0)
        eq_log.append(cash + mtm)
    return pd.Series(eq_log, index=trading_days)

print(f"\nRunning {len(LIFESPANS)*len(MONEYNESS)} cells...")
records = []
for L in LIFESPANS:
    for m in MONEYNESS:
        d = int(SELF_DENOMS.loc[L, m])
        eq = simulate(L, m, d)
        # raw DD on full curve
        raw_dd = (eq / eq.cummax().replace(0, np.nan) - 1.0).min()
        # DD on stable period: skip first 2 years AND require equity > $50k
        stable_start = trading_days[504]  # ~2 years in
        eq_stable = eq[(eq.index >= stable_start) & (eq > 50_000)]
        if len(eq_stable) > 50:
            stable_dd = (eq_stable / eq_stable.cummax() - 1.0).min()
        else:
            stable_dd = np.nan
        records.append({"lifespan": L, "moneyness": m, "denom": d,
                        "final": eq.iloc[-1], "raw_dd": raw_dd, "stable_dd": stable_dd})
    print(f"  L={L:.1f} done")

R = pd.DataFrame(records)
raw   = R.pivot(index="lifespan", columns="moneyness", values="raw_dd") * 100
stab  = R.pivot(index="lifespan", columns="moneyness", values="stable_dd") * 100

pd.set_option("display.float_format", lambda x: f"{x:>9,.1f}")
pd.set_option("display.width", 200)
print("\n=== RAW max drawdown % (full equity curve) ===")
print(raw.round(1).to_string())
print("\n=== STABLE max drawdown % (after year 2 + equity > $50k) ===")
print(stab.round(1).to_string())

# plot side by side
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
for ax, data, title in [(axes[0], raw, "RAW max DD (full curve, includes ramp-up)"),
                         (axes[1], stab, "STABLE max DD (after yr2, equity > $50k)")]:
    im = ax.imshow(data.values, aspect="auto", cmap="Reds_r", vmin=-100, vmax=0, origin="lower")
    ax.set_xticks(range(len(MONEYNESS))); ax.set_xticklabels([f"{int(m*100)}%" for m in MONEYNESS])
    ax.set_yticks(range(len(LIFESPANS))); ax.set_yticklabels([f"{L:.1f}y" for L in LIFESPANS])
    ax.set_xlabel("Moneyness"); ax.set_ylabel("Lifespan")
    ax.set_title(title, fontsize=12)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.values[i, j]
            ax.text(j, i, f"{v:.0f}%" if not pd.isna(v) else "—", ha="center", va="center",
                    fontsize=14, color="white", fontweight="bold")
    plt.colorbar(im, ax=ax)
plt.tight_layout()
out = r"C:\Users\iirya\leap_dd_stable.png"
plt.savefig(out, dpi=150)
print(f"\nSaved chart -> {out}")
