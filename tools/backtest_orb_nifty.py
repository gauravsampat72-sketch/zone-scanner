"""Positional ORB with pyramiding and stop-and-reverse on NIFTY 50 (5-minute candles).

Rules (from Karan):
  - Opening range (OR) = first 15 minutes. First breakout of the day (until 14:30):
    above OR high = BUY signal, below OR low = SELL signal.
  - No intraday booking; positions are held overnight until a stop-loss is hit.
  - Same-direction signal on a later day: add 1 qty (2nd day 2nd qty, 3rd day 3rd qty ...).
    Each qty's SL = other side of the OR of the day it was added.
  - Opposite signal while a position is open: reverse. If long N qty, sell N+1 (close the
    longs and go 1 qty short), and vice versa. The new qty's SL = other side of that day's OR.
  - If ANY stop-loss is hit, square off everything; a fresh position only from the next day.
  - Expenses: COST per leg (env ORB_COST, default 0.04%) on every buy and every sell.
Variants for comparison: reverse vs ignore opposite signals; stop = tightest of all qty
(Karan's rule) vs stop = first qty's SL kept for the whole position.
Data: NIFTY 50 index 5-minute candles from Angel One (index level, not futures).
"""
import base64
import gzip
import io
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scanner as SC  # noqa: E402

COST = float(os.environ.get("ORB_COST", "0.0004"))
UNTIL = 14 * 60 + 30
TOKEN = "99926000"
# stop: "latest" = every new trigger moves the SL of ALL qty to that day's OR (Karan's rule),
#       "tight" = each qty keeps its own SL, the tightest one closes all, "first" = first qty's SL
VARIANTS = [dict(rev=True, stop="latest"), dict(rev=False, stop="latest"),
            dict(rev=True, stop="tight"), dict(rev=False, stop="tight")]


def load_nifty():
    path = SC.store_path("NIFTY", "5")
    if os.path.exists(path):
        df = pd.read_pickle(path)
        print("store NIFTY 5m:", df.index.min(), df.index.max(), len(df), flush=True)
    api = SC.login()
    end = datetime.now(SC.IST).replace(tzinfo=None)
    start = datetime(2016, 1, 1)
    parts = []
    s = start
    while s < end:
        e = min(s + timedelta(days=85), end)
        d, ok = SC.fetch(api, TOKEN, "FIVE_MINUTE", s, e)
        if ok and not d.empty:
            parts.append(d)
        s = e + timedelta(minutes=1)
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    print("fetched NIFTY 5m:", df.index.min(), df.index.max(), len(df), flush=True)
    return df


def hhmm(m):
    return f"{int(m) // 60:02d}:{int(m) % 60:02d}"


def run(days, v):
    rows, units, side, pos = [], [], 0, 0

    def close_all(date, t, price, reason):
        nonlocal units, side
        for u in units:
            rows.append(dict(pos=pos, layer=u["layer"], side="BUY" if side == 1 else "SELL",
                             entry_date=u["d"], entry_time=u["t"], entry=u["p"], sl=u["sl"],
                             exit_date=date, exit_time=t, exit=float(price), reason=reason,
                             units_in_pos=len(units)))
        units, side = [], 0

    def stop_level():
        if v["stop"] == "first":
            return units[0]["sl"]
        if v["stop"] == "latest":
            return units[-1]["sl"]
        return max(u["sl"] for u in units) if side == 1 else min(u["sl"] for u in units)

    for date, t, o, h, l, c in days:
        has_or = len(t) >= 4 and t[0] == 9 * 60 + 15
        orh = h[:3].max() if has_or else None
        orl = l[:3].min() if has_or else None
        done_signal = False
        for k in range(len(t)):
            if units:
                st = stop_level()
                if side == 1 and (o[k] <= st or l[k] <= st):
                    close_all(date, hhmm(t[k]), min(o[k], st), "SL")
                    break
                if side == -1 and (o[k] >= st or h[k] >= st):
                    close_all(date, hhmm(t[k]), max(o[k], st), "SL")
                    break
            if not has_or or done_signal or k < 3 or t[k] > UNTIL:
                continue
            up, dn = h[k] > orh, l[k] < orl
            if up and dn:
                done_signal = True
                continue
            sig = 1 if up else -1 if dn else 0
            if not sig:
                continue
            done_signal = True
            price = max(orh, o[k]) if sig == 1 else min(orl, o[k])
            if units and sig != side:
                if not v["rev"]:
                    continue
                close_all(date, hhmm(t[k]), price, "Reversed (opposite signal)")
            if not units:
                pos += 1
                side = sig
            units.append(dict(d=date, t=hhmm(t[k]), p=float(price), sl=float(orl if sig == 1 else orh),
                              layer=len(units) + 1))
            st = stop_level()
            if (side == 1 and l[k] <= st) or (side == -1 and h[k] >= st):
                close_all(date, hhmm(t[k]), st, "SL")
                break
    if units:
        close_all(days[-1][0], hhmm(days[-1][1][-1]), days[-1][5][-1], "Still open (valued at last close)")
    return rows


def main():
    df = load_nifty()
    m = df.index.hour * 60 + df.index.minute
    df = df[(m >= 9 * 60 + 15) & (m <= 15 * 60 + 25)]
    mins = (df.index.hour * 60 + df.index.minute).values
    O, H, L, C = (df[k].values for k in ("open", "high", "low", "close"))
    days = []
    for day, idx in pd.Series(np.arange(len(df)), index=df.index.normalize()).groupby(level=0):
        ii = idx.values
        days.append((day.strftime("%Y-%m-%d"), mins[ii], O[ii], H[ii], L[ii], C[ii]))
    print("days", len(days), days[0][0], days[-1][0], "cost per leg", COST, flush=True)
    for vi, v in enumerate(VARIANTS):
        r = pd.DataFrame(run(days, v))
        s = np.where(r["side"] == "BUY", 1, -1)
        net = (r["exit"] - r["entry"]) * s - COST * (r["entry"] + r["exit"])
        p = r.assign(net=net).groupby("pos").agg(net=("net", "sum"), u=("layer", "max"))
        print(f"variant {vi} {v}: qty {len(r)} positions {len(p)} win% {(p.net > 0).mean() * 100:.1f} "
              f"net {net.sum():.1f} max qty {p.u.max()}", flush=True)
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb") as g:
            g.write(r.round({"entry": 2, "sl": 2, "exit": 2}).to_csv(index=False).encode())
        b = base64.b64encode(buf.getvalue()).decode()
        print(f"=====BEGIN N{vi} {len(r)}=====")
        for i in range(0, len(b), 4000):
            print(b[i:i + 4000])
        print(f"=====END N{vi}=====", flush=True)


if __name__ == "__main__":
    sys.exit(main())
