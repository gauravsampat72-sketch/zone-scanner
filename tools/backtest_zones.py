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


def build_zones_new(df):
    """Zones with the current marking rules in zones.py (v2), with life and metadata."""
    n = len(df)
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    a = Z.atr(df)
    body = np.abs(c - o)
    alive, pending, allz, used = [], [], [], set()
    for t in range(n):
        for z in list(pending):
            if t <= z["created"]:
                continue
            need = max(Z.LEG_OUT * (z["top"] - z["bottom"]), z["atr"])
            if z["kind"] == "demand":
                back, away = l[t] <= z["top"], h[t] >= z["top"] + need
            else:
                back, away = h[t] >= z["bottom"], l[t] <= z["bottom"] - need
            if back:
                pending.remove(z)
            elif away:
                pending.remove(z)
                z["created"] = t
                alive.append(z)
                allz.append(z)
                same = [x for x in alive if x["kind"] == z["kind"]]
                if len(same) > Z.MAX_ZONES:
                    same[0]["end"] = t
                    alive.remove(same[0])
        for z in list(alive):
            if t <= z["created"]:
                continue
            if (z["kind"] == "demand" and c[t] < z["bottom"]) or (z["kind"] == "supply" and c[t] > z["top"]):
                z["end"] = t
                alive.remove(z)
        d = Z.detect_zone(t, o, h, l, c, a, body)
        if d is None or d["base0"] in used:
            continue
        used.add(d["base0"])
        z = dict(kind=d["kind"], top=d["top"], bottom=d["bottom"], created=t, end=n, atr=a[t],
                 dep=d["dep"], nb=d["nb"])
        if any(x["kind"] == z["kind"] and x["created"] >= t - (Z.MAX_DEP + Z.MAX_BASE)
               and x["bottom"] <= z["top"] and z["bottom"] <= x["top"] for x in alive + pending):
            continue
        pending.append(z)
    return allz


OLD_MAX_BASE = 4


def build_zones(df):
    """The OLD marking rules (before v2), kept for comparison."""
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
        for i in range(1, OLD_MAX_BASE + 1):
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
        if any(x["kind"] == z["kind"] and x["created"] >= t - (Z.MAX_DEP + OLD_MAX_BASE)
               and x["bottom"] <= z["top"] and z["bottom"] <= x["top"] for x in alive):
            continue
        alive.append(z)
        allz.append(z)
        same = [x for x in alive if x["kind"] == z["kind"]]
        if len(same) > Z.MAX_ZONES:
            same[0]["end"] = t
            alive.remove(same[0])
    return allz


RRS = (1.0, 1.5, 2.0, 3.0)


def simulate(o, h, l, c, t0, entry, stop, long, hold, check_same=False):
    """R for each target in RRS (R clipped to -3 so unadjusted splits/bonuses can't dominate)."""
    out = {}
    for rr in RRS:
        r = _sim(o, h, l, c, t0, entry, stop, long, hold, check_same, rr)
        if r is None:
            return None
        out[rr] = max(r, -3.0)
    return out


def _sim(o, h, l, c, t0, entry, stop, long, hold, check_same, RR):
    risk = (entry - stop) if long else (stop - entry)
    if risk <= 0 or risk < 0.0005 * entry:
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


def trades_for(df, tf, dzones=None, rng=None, marking="old"):
    """All trades of all variants for one stock/timeframe: list of (variant, R-dict, features)."""
    if len(df) < 200:
        return []
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    a = Z.atr(df)
    e50, e200 = ema(c, 50), ema(c, 200)
    hold = MAX_HOLD[tf]
    out = []
    for z in (build_zones_new(df) if marking == "new" else build_zones(df)):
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
            htf = False
            if dzones is not None and tf != "D":
                day = df.index[t].normalize()
                for dz in dzones:
                    if dz["kind"] == z["kind"] and dz["start"] < day <= dz["stop"] and \
                            dz["bottom"] <= top and bot <= dz["top"]:
                        htf = True
                        break
            mins = df.index[t].hour * 60 + df.index[t].minute
            feat = dict(tf=tf, dep=round(z["dep"], 2), nb=z["nb"], h=round(height, 2), trend=bool(trend),
                        age=age, long=long, htf=htf, tod=("D" if tf == "D" else "open" if mins < 600
                                                          else "late" if mins >= 870 else "mid"))
            if not first_touch_done:
                first_touch_done = True
                held = -1.0
                for u in range(t, min(len(c), t + MAX_HOLD[tf])):
                    if (long and h[u] >= top + za) or (not long and l[u] <= bot - za):
                        held = 1.0
                        break
                    if (long and c[u] < bot) or (not long and c[u] > top):
                        break
                out.append(("held", {rr: held for rr in RRS}, feat))
                entry = min(o[t], top) if long else max(o[t], bot)
                # current rule: stop exactly at the far edge of the zone
                for var, stop in (("touch", bot if long else top),
                                  ("touch_buf", bot - 0.25 * za if long else top + 0.25 * za)):
                    r = simulate(o, h, l, c, t, entry, stop, long, hold, check_same=True)
                    if r is not None:
                        out.append((var, r, feat))
                # random baseline: same direction and stop distance, random later candle, no zone
                if rng is not None and marking == "old":
                    u = int(rng.integers(200, len(c) - 2))
                    dist = abs(entry - (bot - 0.25 * za if long else top + 0.25 * za))
                    stop_r = c[u] - dist if long else c[u] + dist
                    r = simulate(o, h, l, c, u, c[u], stop_r, long, hold)
                    if r is not None:
                        out.append(("random", r, feat))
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
                            out.append(("confirm", r, dict(feat, age=u - z["created"], ts=str(df.index[u]))))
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
    return [(n, m + ":" + v, r, f) for m in ("new",) for n, v, r, f in _one_stock(path, m)
            if v == "confirm"]


def _one_stock(path, marking):
    name = os.path.basename(path).split(".")[0]
    res = []
    rng = np.random.default_rng(abs(hash(name)) % 2 ** 32)
    try:
        dzones = None
        dp = path.replace(".15.pkl.gz", ".D.pkl.gz")
        if os.path.exists(dp):
            dd = pd.read_pickle(dp)
            dd = dd[~dd.index.duplicated(keep="last")].sort_index()
            res += [(name, *x) for x in trades_for(dd, "D", rng=rng, marking=marking)]
            if len(dd) >= 200:
                dzones = [dict(kind=z["kind"], top=z["top"], bottom=z["bottom"],
                               start=dd.index[z["created"]].normalize(),
                               stop=dd.index[min(z["end"], len(dd) - 1)].normalize())
                          for z in (build_zones_new(dd) if marking == "new" else build_zones(dd))]
        d15 = pd.read_pickle(path)
        d15 = d15[~d15.index.duplicated(keep="last")].sort_index()
        res += [(name, *x) for x in trades_for(d15, "15m", dzones, rng, marking)]
        now = d15.index[-1] + pd.Timedelta(days=1)
        for tf, m in (("60m", 60), ("75m", 75)):
            res += [(name, *x) for x in trades_for(Z.resample_intraday(d15, m, now), tf, dzones, rng, marking)]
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
    df = pd.DataFrame([dict(stock=s, var=v, R=r[2.0], R1=r[1.0], R15=r[1.5], R3=r[3.0], **f)
                       for s, v, r, f in rows])
    os.makedirs("research", exist_ok=True)
    df.to_csv("research/trades.csv.gz", index=False)
    report = {}
    lines = ["# Zone backtest", ""]

    def add(title, frame, by):
        lines.append(f"## {title}")
        lines.append("| " + " | ".join(by) + " | trades | win % | avg R @1R | @1.5R | @2R | @3R |")
        lines.append("|" + "---|" * (len(by) + 6))
        for key, g in frame.groupby(by):
            key = key if isinstance(key, tuple) else (key,)
            s = stats(g["R"])
            report.setdefault(title, []).append(dict(zip(by, [str(k) for k in key]), **s))
            lines.append("| " + " | ".join(str(k) for k in key) +
                         f" | {s['n']} | {s['win']} | {g['R1'].mean():.3f} | {g['R15'].mean():.3f} | "
                         f"{s['avgR']} | {g['R3'].mean():.3f} |")
        lines.append("")

    a = df[(df["trend"]) & (df["htf"] | (df["tf"] == "D")) & (df["h"] >= 0.5)].copy()
    a["ts"] = pd.to_datetime(a["ts"])
    lines.append("## Grade A (new zones, confirmation entry, SL 0.25 ATR beyond, trend, daily zone, height >= 0.5 ATR)")
    lines.append("| tf | target | trades | target hit % | in profit % | avg R | total R | worst losing streak | max drawdown R | trades/month |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for tf in ["15m", "60m", "75m", "D", "60m+75m+D"]:
        g = a[a["tf"].isin(["60m", "75m", "D"])] if "+" in tf else a[a["tf"] == tf]
        g = g.sort_values("ts")
        months = max(1.0, (g["ts"].max() - g["ts"].min()).days / 30.4) if len(g) else 1
        for col, rr in (("R1", 1.0), ("R15", 1.5), ("R", 2.0), ("R3", 3.0)):
            r = g[col].values
            if not len(r):
                continue
            hit = (r >= rr - 0.2).mean() * 100
            streak = cur = 0
            for x in r:
                cur = cur + 1 if x < 0 else 0
                streak = max(streak, cur)
            eq = np.cumsum(r)
            dd = float((np.maximum.accumulate(eq) - eq).max())
            lines.append(f"| {tf} | {rr}R | {len(r)} | {hit:.1f} | {(r > 0).mean() * 100:.1f} | {r.mean():.3f} | "
                         f"{r.sum():.0f} | {streak} | {dd:.0f} | {len(r) / months:.0f} |")
    lines.append("")
    a["year"] = a["ts"].dt.year
    add("Grade A by year (60m, 75m, D) - 3R", a[a["tf"] != "15m"].assign(R=a["R3"]), ["year"])
    with open("research/results.json", "w") as f:
        json.dump(report, f)
    with open("research/results.md", "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
