"""Demand / supply zone logic and candle resampling.

Rules (same as the TradingView indicator):
- Departure: one candle with body >= DEP_MULT x ATR(14), or 2-3 same-colour candles
  whose combined move is >= MULTI_MULT x ATR
- Base: 1..MAX_BASE consecutive candles right before it, each with body <= BASE_MULT x ATR
- Demand (green departure): top = highest base body, bottom = lowest base wick
- Supply (red departure):   top = highest base wick, bottom = lowest base body
- A zone is broken when a candle CLOSES beyond it, and is "fresh" until price first touches it.
- BUY / SELL signals:
  * touch: first touch of a fresh demand (BUY) or supply (SELL) zone
  * false breakout (fb): a candle's wick goes beyond the zone but it CLOSES back
    inside - below supply top (SELL) or above demand bottom (BUY). Can repeat on
    later tests of the zone, at most once every FB_GAP candles per zone.
  The stop for a touch is just beyond the zone; for a false breakout, beyond that wick.
"""
import numpy as np
import pandas as pd

ATR_LEN = 14
DEP_MULT = 1.5
BASE_MULT = 0.6
MAX_BASE = 4
MAX_DEP = 3          # departure may be up to 3 candles
MULTI_MULT = 2.0     # combined move of a multi-candle departure, x ATR
MAX_ZONES = 6
FB_GAP = 5           # candles between two false-breakout signals on the same zone
SESSION_START_MIN = 9 * 60 + 15   # 09:15
SESSION_END_MIN = 15 * 60 + 30    # 15:30


def atr(df, length=ATR_LEN):
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    prev_c = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - prev_c), np.abs(l - prev_c)]), axis=0)
    out = np.full(len(tr), np.nan)
    if len(tr) < length:
        return out
    out[length - 1] = tr[:length].mean()
    for i in range(length, len(tr)):
        out[i] = (out[i - 1] * (length - 1) + tr[i]) / length
    return out


def find_signals(df):
    """Return signals fired on the LAST row of df (df = completed candles only)."""
    return analyze(df)[0]


def analyze(df):
    """Return (signals on the last candle, zones still alive at the end, all signal events).
    Each event: dict(i=candle index, side "B"/"S", type "touch"/"fb", kind, top, bottom, stop)."""
    sig, zones, events, _ = analyze_full(df)
    return sig, zones, events


def analyze_full(df):
    """Like analyze, plus the zones that ended after giving at least one signal:
    dict(kind, top, bottom, created, end, broken) where end = candle index where it ended."""
    n = len(df)
    if n < ATR_LEN + MAX_BASE + 2:
        return [], [], [], []
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    a = atr(df)
    body = np.abs(c - o)
    zones = []  # dict(kind, top, bottom, created, touched)
    used_bases = set()
    events = []
    ended = []
    next_id = [0]

    def end_zone(z, t, broken):
        zones.remove(z)
        if z.get("signalled"):
            ended.append(dict(kind=z["kind"], top=z["top"], bottom=z["bottom"], created=z["created"],
                              end=t, broken=broken))

    for t in range(n):
        # 1) update existing zones with candle t
        for z in list(zones):
            if t <= z["created"]:
                continue
            if z["kind"] == "demand":
                if c[t] < z["bottom"]:
                    end_zone(z, t, True)
                    continue
                hit = l[t] <= z["top"]
                fb = l[t] < z["bottom"]          # pierced below, closed back above
                side, stop = "B", (l[t] if fb else z["bottom"])
            else:
                if c[t] > z["top"]:
                    end_zone(z, t, True)
                    continue
                hit = h[t] >= z["bottom"]
                fb = h[t] > z["top"]             # pierced above, closed back below
                side, stop = "S", (h[t] if fb else z["top"])
            typ = None
            if fb and t - z.get("last_fb", -10**9) >= FB_GAP:
                typ = "fb"
                z["last_fb"] = t
            elif hit and not z["touched"]:
                typ = "touch"
            if hit:
                z["touched"] = True
            if typ:
                z["signalled"] = True
                events.append(dict(i=t, side=side, type=typ, kind=z["kind"],
                                   top=float(z["top"]), bottom=float(z["bottom"]), stop=float(stop)))
        # 2) does a departure end at candle t, with a base before it?
        #    departure = 1 big candle (body >= DEP_MULT x ATR), or 2-3 candles of the
        #    same colour whose combined move is >= MULTI_MULT x ATR
        if np.isnan(a[t]) or c[t] == o[t]:
            continue
        up = c[t] > o[t]
        dep_start = None
        for k in range(1, MAX_DEP + 1):
            s = t - k + 1
            if s < 1:
                break
            if any((c[j] > o[j]) != up or c[j] == o[j] for j in range(s, t + 1)):
                break
            move = abs(c[t] - o[s])
            need = DEP_MULT if k == 1 else MULTI_MULT
            if move >= need * a[t]:
                dep_start = s
                break
        if dep_start is None:
            continue
        nb = 0
        for i in range(1, MAX_BASE + 1):
            j = dep_start - i
            if j < 0 or np.isnan(a[j]) or body[j] > BASE_MULT * a[j]:
                break
            nb += 1
        if nb == 0:
            continue
        b0 = dep_start - nb
        if b0 in used_bases:
            continue
        used_bases.add(b0)
        idx = range(b0, dep_start)
        hi_body = max(max(o[j], c[j]) for j in idx)
        lo_body = min(min(o[j], c[j]) for j in idx)
        hi_wick = max(h[j] for j in idx)
        lo_wick = min(l[j] for j in idx)
        if up:
            z = dict(kind="demand", top=hi_body, bottom=lo_wick, created=t, touched=False)
        else:
            z = dict(kind="supply", top=hi_wick, bottom=lo_body, created=t, touched=False)
        next_id[0] += 1
        z["id"] = next_id[0]
        # skip if it repeats a zone just made from (nearly) the same base
        if any(x["kind"] == z["kind"] and x["created"] >= t - (MAX_DEP + MAX_BASE)
               and x["bottom"] <= z["top"] and z["bottom"] <= x["top"] for x in zones):
            continue
        zones.append(z)
        same = [x for x in zones if x["kind"] == z["kind"]]
        if len(same) > MAX_ZONES:
            end_zone(same[0], t, False)
    signals = [dict(e, close=float(c[-1]), time=df.index[-1]) for e in events if e["i"] == n - 1]
    return signals, zones, events, ended


def resample_intraday(df5, minutes, now):
    """Build N-minute candles from 5-minute candles, aligned to 09:15 each day.
    Only candles that have fully closed by `now` are returned."""
    if df5.empty:
        return df5
    d = df5.copy()
    mins = d.index.hour * 60 + d.index.minute
    d = d[(mins >= SESSION_START_MIN) & (mins < SESSION_END_MIN)]
    mins = d.index.hour * 60 + d.index.minute
    bucket = (mins - SESSION_START_MIN) // minutes
    day = d.index.normalize()
    start = day + pd.to_timedelta(SESSION_START_MIN + bucket * minutes, unit="m")
    g = d.groupby(start)
    out = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "volume": g["volume"].sum(),
    })
    end_min = np.minimum(
        out.index.hour * 60 + out.index.minute + minutes, SESSION_END_MIN)
    end = out.index.normalize() + pd.to_timedelta(end_min, unit="m")
    return out[end <= now]
