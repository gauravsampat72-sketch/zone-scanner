"""Positional ORB with pyramiding (5-minute candles, all stored F&O stocks).

Rules (from Karan):
  - Daily opening range (OR) = first 15 minutes. Breakout above OR high = BUY signal,
    below OR low = SELL signal (first breakout of the day, entries until 14:30).
  - No intraday booking: a position stays open overnight until a stop-loss is hit.
  - Each day the same-direction signal comes again, add 1 more qty (2nd day 2nd qty,
    3rd day 3rd qty ...). Each added qty has its own SL = other side of that day's OR.
  - If ANY stop-loss is hit, the whole position is squared off. A fresh position can
    start from the next day.
  - Opposite-direction signals while a position is open are ignored (only an SL exits).
  - Expenses: COST (env ORB_COST, default 0.06%) on every buy leg and every sell leg.
  - Fills: breakout at the OR level (or the candle open if it gapped past); stop at the SL
    level, or at the open if price gapped through it. If the entry candle also reaches the
    stop, it counts as stopped.
  - Price data is not adjusted for splits/bonuses: an overnight jump of more than 30% while a
    position is open is treated as a corporate action and the position is closed at the
    previous close (no profit/loss from the jump).
  - Positions still open at the end of the data are valued at the last close ("open").
Variants: all signals / only days whose first-15-minute volume is >= 1.5x its 10-day average.
"""
import base64
import glob
import gzip
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

COST = float(os.environ.get("ORB_COST", "0.0006"))
UNTIL = 14 * 60 + 30
GAP_CA = 0.30
VARIANTS = [dict(vol=0), dict(vol=1.5)]


def hhmm(m):
    return f"{int(m) // 60:02d}:{int(m) % 60:02d}"


def run(days, v, name):
    """days: list of (date, mins, o, h, l, c, orvol_ratio). Returns unit rows."""
    rows = []
    units = []          # dicts: entry_date, entry_time, entry, sl, layer
    side = 0
    pos_id = 0
    prev_close = None

    def close_all(date, t, price, reason):
        nonlocal units, side
        for u in units:
            rows.append(dict(stock=name, pos=pos_id, layer=u["layer"], side="BUY" if side == 1 else "SELL",
                             entry_date=u["entry_date"], entry_time=u["entry_time"], entry=u["entry"],
                             sl=u["sl"], exit_date=date, exit_time=t, exit=float(price), reason=reason,
                             units_in_pos=len(units)))
        units, side = [], 0

    for date, t, o, h, l, c, ratio in days:
        if units and prev_close and abs(o[0] / prev_close - 1) > GAP_CA:
            close_all(date, "09:15", prev_close, "Corporate action / data gap (closed at prev close)")
        has_or = len(t) >= 4 and t[0] == 9 * 60 + 15
        orh = h[:3].max() if has_or else None
        orl = l[:3].min() if has_or else None
        allowed = has_or and (not v["vol"] or (ratio is not None and ratio >= v["vol"]))
        sl_hit_today = False
        added = False
        for k in range(len(t)):
            # 1) stop check for the open position
            if units:
                stop = max(u["sl"] for u in units) if side == 1 else min(u["sl"] for u in units)
                if side == 1 and (o[k] <= stop or l[k] <= stop):
                    close_all(date, hhmm(t[k]), min(o[k], stop) if o[k] <= stop else stop, "SL")
                    sl_hit_today = True
                elif side == -1 and (o[k] >= stop or h[k] >= stop):
                    close_all(date, hhmm(t[k]), max(o[k], stop) if o[k] >= stop else stop, "SL")
                    sl_hit_today = True
            if sl_hit_today:
                break
            # 2) breakout signal (after the OR, once a day)
            if not allowed or added or k < 3 or t[k] > UNTIL:
                continue
            up, dn = h[k] > orh, l[k] < orl
            if up and dn:
                added = True                     # both sides in one candle: skip the day
                continue
            sig = 1 if up else -1 if dn else 0
            if sig == 0:
                continue
            added = True
            if units and sig != side:
                continue                         # opposite signal ignored while in a position
            if not units:
                pos_id += 1
                side = sig
            entry = max(orh, o[k]) if sig == 1 else min(orl, o[k])
            sl = orl if sig == 1 else orh
            units.append(dict(entry_date=date, entry_time=hhmm(t[k]), entry=float(entry), sl=float(sl),
                              layer=len(units) + 1))
            # entry candle reaching the (new, tightest) stop
            stop = max(u["sl"] for u in units) if side == 1 else min(u["sl"] for u in units)
            if (side == 1 and l[k] <= stop) or (side == -1 and h[k] >= stop):
                close_all(date, hhmm(t[k]), stop, "SL")
                sl_hit_today = True
                break
        prev_close = c[-1]
    if units:
        close_all(days[-1][0], hhmm(days[-1][1][-1]), days[-1][5][-1], "Still open (valued at last close)")
    return rows


def one_stock(path):
    name = os.path.basename(path).split(".")[0]
    try:
        df = pd.read_pickle(path)
    except Exception as e:
        print("failed", name, e, flush=True)
        return []
    df = df[~df.index.duplicated(keep="last")].sort_index()
    m = df.index.hour * 60 + df.index.minute
    df = df[(m >= 9 * 60 + 15) & (m <= 15 * 60 + 25)]
    mins = (df.index.hour * 60 + df.index.minute).values
    O, H, L, C, Vv = (df[k].values for k in ("open", "high", "low", "close", "volume"))
    days, orv = [], []
    for day, idx in pd.Series(np.arange(len(df)), index=df.index.normalize()).groupby(level=0):
        ii = idx.values
        t = mins[ii]
        ov = Vv[ii][:3].sum() if t[0] == 9 * 60 + 15 else 0
        prev = [x for x in orv[-10:] if x > 0]
        ratio = ov / np.mean(prev) if (len(prev) >= 5 and ov > 0) else None
        orv.append(ov)
        days.append((day.strftime("%Y-%m-%d"), t, O[ii], H[ii], L[ii], C[ii], ratio))
    out = []
    for vi, v in enumerate(VARIANTS):
        for r in run(days, v, name):
            r["v"] = vi
            out.append(r)
    return out


def dump(df, tag):
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as g:
        g.write(df.to_csv(index=False).encode())
    b = base64.b64encode(buf.getvalue()).decode()
    print(f"=====BEGIN {tag} {len(df)}=====")
    for i in range(0, len(b), 4000):
        print(b[i:i + 4000])
    print(f"=====END {tag}=====", flush=True)


def main():
    files = sorted(f for f in glob.glob("store/*.5.pkl.gz")
                   if os.path.basename(f).split(".")[0] not in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"))
    print(len(files), "stocks, cost per leg", COST, flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for r in pool.map(one_stock, files, chunksize=2):
            rows += r
    df = pd.DataFrame(rows)
    sgn = np.where(df["side"] == "BUY", 1, -1)
    df["gross"] = (df["exit"] - df["entry"]) * sgn
    df["exp"] = COST * (df["entry"] + df["exit"])
    df["net"] = df["gross"] - df["exp"]
    for vi in range(len(VARIANTS)):
        g = df[df["v"] == vi]
        p = g.groupby(["stock", "pos"]).agg(net=("net", "sum"), units=("layer", "max"))
        print(f"variant {vi}: units {len(g)} positions {len(p)} pos win% {(p['net'] > 0).mean() * 100:.1f} "
              f"net {g['net'].sum():.0f} gross {g['gross'].sum():.0f} exp {g['exp'].sum():.0f} "
              f"max units {p['units'].max()} avg units {p['units'].mean():.2f}", flush=True)
        dump(g.drop(columns=["v", "gross", "exp", "net"]).round({"entry": 2, "sl": 2, "exit": 2}), f"P{vi}")


if __name__ == "__main__":
    sys.exit(main())
