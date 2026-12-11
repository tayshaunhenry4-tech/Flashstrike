#!/usr/bin/env python3
"""Usage: python analyze_flashstrike.py FlashStrike_Volatility_25_Index_50025.csv FlashStrike_Volatility_50_Index_50050.csv
CSV journals are in MT5: File > Open Data Folder (Common) > Files."""
import sys, math
import pandas as pd, numpy as np

MIN_TRADES = 100

def load(p):
    d = pd.read_csv(p)
    o = d[d.event == "OPEN"].drop(columns=["pnl", "exit_price", "exit_reason"]).set_index("position_id")
    c = d[d.event == "CLOSE"].groupby("position_id").agg(
        pnl=("pnl", "sum"), exit_reason=("exit_reason", "last"), close_time=("time", "last"))
    t = o.join(c, how="inner").reset_index()
    fmt = "%Y.%m.%d %H:%M:%S"
    t["time"] = pd.to_datetime(t["time"], format=fmt)
    t["close_time"] = pd.to_datetime(t["close_time"], format=fmt)
    t["R"] = t.pnl / t.risk_money
    return t.sort_values("close_time").reset_index(drop=True)

def metrics(t):
    w, l = t[t.pnl > 0], t[t.pnl <= 0]
    eq = t.pnl.cumsum()
    dd = (eq.cummax() - eq).max()
    days = max((t.close_time.max() - t.time.min()).total_seconds() / 86400, 1)
    n = len(t); sd = t.R.std(ddof=1) if n > 1 else float("nan")
    return dict(trades=n, win_rate=len(w) / n, net=t.pnl.sum(),
                profit_factor=(w.pnl.sum() / abs(l.pnl.sum())) if l.pnl.sum() != 0 else float("inf"),
                max_dd_money=dd, avg_win=w.pnl.mean(), avg_loss=l.pnl.mean(),
                trades_per_day=n / days, expectancy_R=t.R.mean(), exp_R_sd=sd,
                exp_R_ci_low=t.R.mean() - 1.96 * sd / math.sqrt(n))

def losses(t):
    print("\n  Weak spots (n>=10, negative avg R):")
    found = False
    for col in ["setup", "direction", "regime", "m1_confirm", "exit_reason"]:
        for k, g in t.groupby(col):
            if len(g) >= 10 and g.R.mean() < 0:
                found = True
                print(f"   {col}={k}: n={len(g)} win%={(g.pnl>0).mean():.0%} avgR={g.R.mean():.2f}")
    t = t.assign(hour=t.time.dt.hour)
    for k, g in t.groupby("hour"):
        if len(g) >= 10 and g.R.mean() < 0:
            found = True; print(f"   hour={k:02d}: n={len(g)} avgR={g.R.mean():.2f}")
    if not found: print("   none with enough data")

res = {}
for p in sys.argv[1:]:
    t = load(p); m = metrics(t); res[p] = (t, m)
    print(f"\n=== {p} ===")
    for k, v in m.items(): print(f"  {k:15s} {v:.4f}" if isinstance(v, float) else f"  {k:15s} {v}")
    if m["trades"] < MIN_TRADES: print(f"  !! only {m['trades']} trades - need {MIN_TRADES}+ before judging")
    losses(t)

if len(res) == 2:
    (ta, a), (tb, b) = res.values()
    ok = lambda m: m["trades"] >= MIN_TRADES and m["net"] > 0 and m["profit_factor"] >= 1.3 and m["exp_R_ci_low"] > 0
    print("\n=== VERDICT ===")
    pa, pb = ok(a), ok(b)
    if not (pa or pb): print("Neither market shows a demonstrable edge after costs. Do not go live.")
    else:
        se = math.sqrt(a["exp_R_sd"]**2 / a["trades"] + b["exp_R_sd"]**2 / b["trades"])
        z = (a["expectancy_R"] - b["expectancy_R"]) / se if se else 0
        names = list(res.keys())
        if pa and pb and abs(z) < 1.96: print("Both pass, difference not statistically significant.")
        else: print("Further testing candidate:", names[0] if (pa and (not pb or z > 0)) else names[1])
