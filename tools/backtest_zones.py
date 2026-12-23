"""Backtest of the demand/supply zone rules (zones.py) on the stored history, with variants.

Run in GitHub Actions (research.yml): reads store/*.pkl.gz, writes research/results.json + .md

Trade model (per zone signal):
  touch    - limit order at the zone edge (demand top / supply bottom); filled when price
             reaches it (at the open if it gaps through). Stop as given by the variant.
  fb       - false breakout: enter at the close of the candle that pierced and closed back.
  confirm  - wait for a candle that touches the zone and closes back out of it in the
             trade direction (demand: close above the zone top, green candle); enter at close.
  Target = 2R. If stop and target fall in the same candle, it counts as a loss.
  A gap through the stop exits at the open (can lose more than 1R).
  Exit at close after MAX_HOLD candles if neither is hit.
  Costs: 0.05% of price round trip, converted into R.
"""
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import zones as Z  # noqa: E402

MAX_HOLD = {"15m": 100, "60m": 60, "75m": 60, "D": 40}
COST = 0.0005
RR = 2.0


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().values


def build_zones(df):
    """Same zone rules as zones.analyze_full, but returns every zone with its life and metadata."""
    n = len(df)
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    a = Z.atr(df)
    body = np.abs(c - o)
    alive, allz, used = [], [], set()
    for t in range(n):
        for z in list(alive):
            if t <= z["created"]:
                continue
            if (z["kind"] == "demand" and c[t] < z["bottom"]) or (z["kind"] == "supply" and c[t] > z["top"]):
                z["end"] = t
                alive.remove(z)
        if np.isnan(a[t]) or c[t] == o[t]:
            continue
        up = c[t] > o[t]
        dep_start, dep_k = None, 0
        for k in range(1, Z.MAX_DEP + 1):
            s = t - k + 1
            if s < 1:
                break
            if any((c[j] > o[j]) != up or c[j] == o[j] for j in range(s, t + 1)):
                break
            if abs(c[t] - o[s]) >= (Z.DEP_MULT if k == 1 else Z.MULTI_MULT) * a[t]:
                dep_start, dep_k = s, k
                break
        if dep_start is None:
            continue
        nb = 0
        for i in range(1, Z.MAX_BASE + 1):
            j = dep_start - i
            if j < 0 or np.isnan(a[j]) or body[j] > Z.BASE_MULT * a[j]:
                break
            nb += 1
        if nb == 0:
            continue
        b0 = dep_start - nb
        if b0 in used:
            continue
        used.add(b0)
        idx = range(b0, dep_start)
        hb, lb = max(max(o[j], c[j]) for j in idx), min(min(o[j], c[j]) for j in idx)
        hw, lw = max(h[j] for j in idx), min(l[j] for j in idx)
        if up:
            z = dict(kind="demand", top=hb, bottom=lw)
        else:
            z = dict(kind="supply", top=hw, bottom=lb)
        z.update(created=t, end=n, atr=a[t], dep=abs(c[t] - o[dep_start]) / a[t], nb=nb, depk=dep_k,
                 base0=b0)
        if any(x["kind"] == z["kind"] and x["created"] >= t - (Z.MAX_DEP + Z.MAX_BASE)
               and x["bottom"] <= z["top"] and z["bottom"] <= x["top"] for x in alive):
            continue
        alive.append(z)
        allz.append(z)
        same = [x for x in alive if x["kind"] == z["kind"]]
        if len(same) > Z.MAX_ZONES:
            same[0]["end"] = t
            alive.remove(same[0])
    return allz


def simulate(o, h, l, c, t0, entry, stop, long, hold, check_same=False):
    risk = (entry - stop) if long else (stop - entry)
    if risk <= 0:
        return None
    tgt = entry + RR * risk if long else entry - RR * risk
    cost_r = COST * entry / risk
    if check_same and ((long and l[t0] <= stop) or (not long and h[t0] >= stop)):
        return -1 - cost_r
    for t in range(t0 + 1, min(len(c), t0 + 1 + hold)):
        if long:
            if o[t] <= stop:
                return (o[t] - entry) / risk - cost_r
            if l[t] <= stop:
                return -1 - cost_r
            if h[t] >= tgt:
                return RR - cost_r
        else:
            if o[t] >= stop:
                return (entry - o[t]) / risk - cost_r
            if h[t] >= stop:
                return -1 - cost_r
            if l[t] <= tgt:
                return RR - cost_r
    t = min(len(c), t0 + 1 + hold) - 1
    if t <= t0:
        return None
    return ((c[t] - entry) if long else (entry - c[t])) / risk - cost_r


def trades_for(df, tf):
    """All trades of all variants for one stock/timeframe: list of (variant, type, R, features)."""
    if len(df) < 200:
        return []
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    a = Z.atr(df)
    e50, e200 = ema(c, 50), ema(c, 200)
    hold = MAX_HOLD[tf]
    out = []
    for z in build_zones(df):
        long = z["kind"] == "demand"
        top, bot, za = z["top"], z["bottom"], z["atr"]
        height = (top - bot) / za if za else 0
        first_touch_done = False
        last_fb = -10 ** 9
        for t in range(z["created"] + 1, min(z["end"] + 1, len(c))):
            if long:
                hit = l[t] <= top
                fb = l[t] < bot and c[t] >= bot
            else:
                hit = h[t] >= bot
                fb = h[t] > top and c[t] <= top
            if not hit:
                continue
            trend = (e50[t] > e200[t]) if long else (e50[t] < e200[t])
            age = t - z["created"]
            feat = dict(tf=tf, dep=round(z["dep"], 2), nb=z["nb"], h=round(height, 2), trend=bool(trend),
                        age=age, long=long)
            if not first_touch_done:
                first_touch_done = True
                entry = min(o[t], top) if long else max(o[t], bot)
                # current rule: stop exactly at the far edge of the zone
                for var, stop in (("touch", bot if long else top),
                                  ("touch_buf", bot - 0.25 * za if long else top + 0.25 * za)):
                    r = simulate(o, h, l, c, t, entry, stop, long, hold, check_same=True)
                    if r is not None:
                        out.append((var, r, feat))
                # confirmation entry: first touching candle that closes back out of the zone
                for u in range(t, min(z["end"] + 1, len(c))):
                    touched = (l[u] <= top) if long else (h[u] >= bot)
                    if not touched:
                        continue
                    if (long and c[u] > top and c[u] > o[u]) or (not long and c[u] < bot and c[u] < o[u]):
                        lo = min(l[u], bot) if long else max(h[u], top)
                        stop = lo - 0.25 * za if long else lo + 0.25 * za
                        r = simulate(o, h, l, c, u, c[u], stop, long, hold)
                        if r is not None:
                            out.append(("confirm", r, dict(feat, age=u - z["created"])))
                        break
                    if (long and c[u] < bot) or (not long and c[u] > top):
                        break
            if fb and t - last_fb >= Z.FB_GAP:
                last_fb = t
                stop = l[t] if long else h[t]
                r = simulate(o, h, l, c, t, c[t], stop, long, hold)
                if r is not None:
                    out.append(("fb", r, feat))
                stop = l[t] - 0.25 * a[t] if long else h[t] + 0.25 * a[t]
                r = simulate(o, h, l, c, t, c[t], stop, long, hold)
                if r is not None:
                    out.append(("fb_buf", r, feat))
    return out


def one_stock(path):
    name = os.path.basename(path).split(".")[0]
    res = []
    try:
        d15 = pd.read_pickle(path)
        d15 = d15[~d15.index.duplicated(keep="last")].sort_index()
        res += [(name, *x) for x in trades_for(d15, "15m")]
        now = d15.index[-1] + pd.Timedelta(days=1)
        for tf, m in (("60m", 60), ("75m", 75)):
            res += [(name, *x) for x in trades_for(Z.resample_intraday(d15, m, now), tf)]
        dp = path.replace(".15.pkl.gz", ".D.pkl.gz")
        if os.path.exists(dp):
            dd = pd.read_pickle(dp)
            dd = dd[~dd.index.duplicated(keep="last")].sort_index()
            res += [(name, *x) for x in trades_for(dd, "D")]
    except Exception as e:
        print("failed", name, e, flush=True)
    return res


def stats(rs):
    rs = np.array(rs)
    if len(rs) == 0:
        return dict(n=0)
    return dict(n=int(len(rs)), win=round(float((rs > 0).mean() * 100), 1),
                sl=round(float((rs <= -0.99).mean() * 100), 1),
                avgR=round(float(rs.mean()), 3), totR=round(float(rs.sum()), 1))


def main():
    files = sorted(glob.glob("store/*.15.pkl.gz"))
    print(len(files), "stocks", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for i, r in enumerate(pool.map(one_stock, files, chunksize=4)):
            rows += r
            if i % 25 == 0:
                print(i, len(rows), flush=True)
    df = pd.DataFrame([dict(stock=s, var=v, R=r, **f) for s, v, r, f in rows])
    os.makedirs("research", exist_ok=True)
    df.to_csv("research/trades.csv.gz", index=False)
    report = {}
    lines = ["# Zone backtest", ""]

    def add(title, frame, by):
        lines.append(f"## {title}")
        lines.append("| " + " | ".join(by) + " | trades | win % | SL % | avg R | total R |")
        lines.append("|" + "---|" * (len(by) + 5))
        for key, g in frame.groupby(by):
            key = key if isinstance(key, tuple) else (key,)
            s = stats(g["R"])
            report.setdefault(title, []).append(dict(zip(by, [str(k) for k in key]), **s))
            lines.append("| " + " | ".join(str(k) for k in key) +
                         f" | {s['n']} | {s['win']} | {s['sl']} | {s['avgR']} | {s['totR']} |")
        lines.append("")

    add("By rule and timeframe", df, ["var", "tf"])
    base = df[df["var"].isin(["touch", "confirm", "fb"])]
    add("Trend filter (EMA50 vs EMA200 in trade direction)", base, ["var", "trend"])
    df["depb"] = pd.cut(df["dep"], [0, 2, 3, 4, 99], labels=["<2", "2-3", "3-4", "4+"]).astype(str)
    df["hb"] = pd.cut(df["h"], [-1, 0.5, 1, 2, 99], labels=["<0.5", "0.5-1", "1-2", "2+"]).astype(str)
    df["ageb"] = pd.cut(df["age"], [0, 20, 100, 500, 10 ** 9], labels=["<20", "20-100", "100-500", "500+"]).astype(str)
    sub = df[df["var"].isin(["touch", "confirm"])]
    add("Departure strength (x ATR)", sub, ["var", "depb"])
    add("Zone height (x ATR)", sub, ["var", "hb"])
    add("Base candles", sub, ["var", "nb"])
    add("Zone age at touch (candles)", sub, ["var", "ageb"])
    add("Long vs short", sub, ["var", "long"])
    good = df[(df["trend"]) & (df["dep"] >= 2) & (df["h"] <= 1.0)]
    add("Combined: trend + departure >= 2 ATR + zone height <= 1 ATR", good, ["var", "tf"])
    with open("research/results.json", "w") as f:
        json.dump(report, f)
    with open("research/results.md", "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
