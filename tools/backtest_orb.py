"""Opening Range Breakout backtest on all stored F&O stocks (5-minute candles).

Rules (classic version):
  Opening range (OR) = high/low of the first 15 minutes (09:15-09:30).
  After the OR, the first candle that trades above the OR high -> BUY at the OR high
  (or at the candle's open if it opened above); first candle below the OR low -> SELL.
  One trade per stock per day. If one candle breaks both sides, the day is skipped.
  Stop = other side of the OR. Exit at stop, or at 15:15 (close of the 15:10 candle).
  If the entry candle also reaches the stop, it counts as stopped.
  Expenses: 0.12% of price on the buy leg and 0.12% on the sell leg. Quantity 1.

Variants: OR 15/30 min, stop at OR other side / OR middle, exit at 15:15 / 2R target,
entries until 14:30 / 11:00, opening volume filter none / >= 1.5x the 10-day average.

Output (job log): summary tables, then the trades of the classic and best variants as
gzip+base64 CSV between markers.
"""
import base64
import glob
import gzip
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

COST = float(os.environ.get("ORB_COST", "0.0012"))   # per leg
EXIT_AT = 15 * 60 + 10           # exit at the close of the 15:10 candle (= 15:15)
VARIANTS = [dict(orm=orm, stop=stop, exit=ex, until=until, vol=vol)
            for orm, stop, ex, until, vol in product((15, 30), ("or", "mid"), ("eod", "2R"),
                                                     (14 * 60 + 30, 11 * 60), (0, 1.5))]
CLASSIC = dict(orm=15, stop="or", exit="eod", until=14 * 60 + 30, vol=0)


def vname(v):
    return (f"OR{v['orm']} | SL {'OR other side' if v['stop'] == 'or' else 'OR middle'} | "
            f"{'exit 15:15' if v['exit'] == 'eod' else '2R target'} | entries till "
            f"{v['until'] // 60}:{v['until'] % 60:02d} | "
            f"{'no volume filter' if not v['vol'] else 'opening vol >= 1.5x'}")


def day_trade(d, v, orvol_ratio):
    """d: one day's candles (arrays). Returns trade dict or None."""
    t, o, h, l, c = d
    n_or = v["orm"] // 5
    if len(t) < n_or + 2 or t[0] != 9 * 60 + 15:
        return None
    if v["vol"] and (orvol_ratio is None or orvol_ratio < v["vol"]):
        return None
    orh, orl = h[:n_or].max(), l[:n_or].min()
    if orh <= orl:
        return None
    side = entry = None
    k0 = None
    for k in range(n_or, len(t)):
        if t[k] > v["until"] or t[k] >= EXIT_AT:
            return None
        up, dn = h[k] > orh, l[k] < orl
        if up and dn:
            return None                    # both sides in one candle: order unknown, skip
        if up:
            side, entry, k0 = 1, max(orh, o[k]), k
            break
        if dn:
            side, entry, k0 = -1, min(orl, o[k]), k
            break
    if side is None:
        return None
    stop = (orl if side == 1 else orh) if v["stop"] == "or" else (orh + orl) / 2
    risk = (entry - stop) * side
    if risk <= 0:
        return None
    target = entry + side * 2 * risk if v["exit"] == "2R" else None
    exit_p = reason = None
    kx = k0
    # entry candle: stop reached after entry?
    if (side == 1 and l[k0] <= stop) or (side == -1 and h[k0] >= stop):
        exit_p, reason = stop, "SL"
    else:
        for k in range(k0 + 1, len(t)):
            kx = k
            if side == 1:
                if o[k] <= stop:
                    exit_p, reason = o[k], "SL"
                elif l[k] <= stop:
                    exit_p, reason = stop, "SL"
                elif target is not None and o[k] >= target:
                    exit_p, reason = o[k], "Target"
                elif target is not None and h[k] >= target:
                    exit_p, reason = target, "Target"
            else:
                if o[k] >= stop:
                    exit_p, reason = o[k], "SL"
                elif h[k] >= stop:
                    exit_p, reason = stop, "SL"
                elif target is not None and o[k] <= target:
                    exit_p, reason = o[k], "Target"
                elif target is not None and l[k] <= target:
                    exit_p, reason = target, "Target"
            if exit_p is not None:
                break
            if t[k] >= EXIT_AT:
                exit_p, reason = c[k], "15:15 exit"
                break
        if exit_p is None:
            exit_p, reason = c[kx], "day end"
    gross = (exit_p - entry) * side
    exp = COST * entry + COST * exit_p
    return dict(side="BUY" if side == 1 else "SELL", entry_time=int(t[k0]), entry=round(float(entry), 2),
                sl=round(float(stop), 2), exit_time=int(t[kx]), exit=round(float(exit_p), 2), reason=reason,
                orh=round(float(orh), 2), orl=round(float(orl), 2), gross=float(gross), exp=float(exp),
                net=float(gross - exp), risk=float(risk))


def one_stock(path):
    name = os.path.basename(path).split(".")[0]
    try:
        df = pd.read_pickle(path)
    except Exception as e:
        print("failed", name, e, flush=True)
        return []
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[(df.index.hour * 60 + df.index.minute >= 9 * 60 + 15) & (df.index.hour * 60 + df.index.minute <= 15 * 60 + 25)]
    mins = (df.index.hour * 60 + df.index.minute).values
    days = df.index.normalize()
    out = []
    orvols = {15: [], 30: []}
    for day, idx in pd.Series(np.arange(len(df)), index=days).groupby(level=0):
        ii = idx.values
        d = (mins[ii], df["open"].values[ii], df["high"].values[ii], df["low"].values[ii], df["close"].values[ii])
        vol = df["volume"].values[ii]
        ratios = {}
        for orm in (15, 30):
            n = orm // 5
            ov = vol[:n].sum() if d[0][0] == 9 * 60 + 15 else 0
            prev = [x for x in orvols[orm][-10:] if x > 0]
            ratios[orm] = (ov / np.mean(prev)) if (len(prev) >= 5 and ov > 0) else None
            orvols[orm].append(ov)
        for vi, v in enumerate(VARIANTS):
            tr = day_trade(d, v, ratios[v["orm"]])
            if tr:
                tr.update(stock=name, date=day.strftime("%Y-%m-%d"), v=vi)
                out.append(tr)
    return out


def hhmm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def dump(df, tag):
    cols = ["date", "stock", "side", "entry_time", "entry", "sl", "exit_time", "exit", "reason",
            "orh", "orl", "gross", "exp", "net"]
    x = df[cols].copy()
    x["entry_time"] = x["entry_time"].map(hhmm)
    x["exit_time"] = x["exit_time"].map(hhmm)
    for col in ("gross", "exp", "net"):
        x[col] = x[col].round(2)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as g:
        g.write(x.to_csv(index=False).encode())
    b = base64.b64encode(buf.getvalue()).decode()
    print(f"=====BEGIN {tag} {len(x)}=====")
    for i in range(0, len(b), 4000):
        print(b[i:i + 4000])
    print(f"=====END {tag}=====", flush=True)


def main():
    files = sorted(f for f in glob.glob("store/*.5.pkl.gz")
                   if os.path.basename(f).split(".")[0] not in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"))
    print(len(files), "stocks", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for i, r in enumerate(pool.map(one_stock, files, chunksize=2)):
            rows += r
            if i % 25 == 0:
                print(i, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df["pct"] = df["net"] / df["entry"] * 100
    print("period", df["date"].min(), "to", df["date"].max())
    summ = []
    for vi, g in df.groupby("v"):
        daily = g.groupby("date")["net"].sum()
        summ.append(dict(v=vi, name=vname(VARIANTS[vi]), trades=len(g), win=(g["net"] > 0).mean() * 100,
                         gross=g["gross"].sum(), exp=g["exp"].sum(), net=g["net"].sum(),
                         avg_pct=g["pct"].mean(), gross_pct=(g["gross"] / g["entry"] * 100).mean(),
                         pf=g.loc[g["net"] > 0, "net"].sum() / max(1e-9, -g.loc[g["net"] < 0, "net"].sum()),
                         days_up=(daily > 0).mean() * 100))
    s = pd.DataFrame(summ).sort_values("avg_pct", ascending=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print("=====SUMMARY=====")
    print(s.to_csv(index=False))
    print("=====ENDSUMMARY=====", flush=True)
    classic = [i for i, v in enumerate(VARIANTS) if v == CLASSIC][0]
    best = int(s.iloc[0]["v"])
    dump(df[df["v"] == classic], f"V{classic}")
    if best != classic:
        dump(df[df["v"] == best], f"V{best}")


if __name__ == "__main__":
    sys.exit(main())
