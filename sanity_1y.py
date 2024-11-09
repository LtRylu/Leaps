"""Sanity check 1y vs longer LEAPs: prices, breakevens, and SPY's actual
annual return distribution since 2000."""
import numpy as np, pandas as pd, yfinance as yf
from scipy.stats import norm

def bs_call(S, K, T, r, q, sigma):
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0)
    d1 = (np.log(S/K) + (r - q + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S*np.exp(-q*T)*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

S = 100.0; r = 0.025; q = 0.0
print(f"{'Strike':>8} {'IV':>5} {'1y prem':>9} {'BE_T=0':>9} {'2y prem':>9} {'sell@1y if S=110':>18}")
print("-"*70)
for sigma in [0.15, 0.20, 0.25]:
    for m in [0.00, 0.05, 0.10, 0.15, 0.20]:
        K = S * (1 + m)
        p1 = bs_call(S, K, T=1.0, r=r, q=q, sigma=sigma)
        # 1y option sold at expiration: need S_T > K + p1 to be profitable
        be1 = (K + p1) / S - 1.0
        p2 = bs_call(S, K, T=2.0, r=r, q=q, sigma=sigma)
        # 2y option sold at 1y if S=110: BS at T=1 with S=110
        sell2_at_110 = bs_call(110.0, K, T=1.0, r=r, q=q, sigma=sigma)
        print(f"  K={K:>4.0f}  {sigma:>4.2f}  ${p1:>7.2f}   {be1*100:>+5.1f}%  ${p2:>7.2f}   "
              f"${sell2_at_110:>5.2f} ({(sell2_at_110/p2-1)*100:+.0f}% return)")

# SPY actual rolling 1y returns
print("\n\nSPY rolling 1-year returns since 2000 (using Adj Close):")
spy = yf.download("SPY", start="2000-01-01", end="2025-12-31",
                  auto_adjust=False, progress=False)["Adj Close"].squeeze()
ret_1y = spy.pct_change(252).dropna()
print(f"  N samples: {len(ret_1y)}")
print(f"  Mean:   {ret_1y.mean()*100:+.2f}%")
print(f"  Median: {ret_1y.median()*100:+.2f}%")
print(f"  Std:    {ret_1y.std()*100:.2f}%")
print(f"  % of years SPY rose >10% (ATM 1y call breakeven roughly): "
      f"{(ret_1y > 0.10).mean()*100:.1f}%")
print(f"  % of years SPY rose >5%:  {(ret_1y > 0.05).mean()*100:.1f}%")
print(f"  % of years SPY rose >0%:  {(ret_1y > 0).mean()*100:.1f}%")
print(f"  % of years SPY fell:      {(ret_1y < 0).mean()*100:.1f}%  (these = 100% loss for ATM 1y calls)")
