"""Demand / supply zone logic and candle resampling.

Zone marking (v2, Dec 2026):
- Base: 1..MAX_BASE consecutive small candles (body <= BASE_MULT x ATR) - the WHOLE run of
  small candles is taken, not just the last few.
- Departure: 1-3 same-colour candles right after the base. The move is measured from the
  base's last close (so a gap counts) to the departure close, and must be >= DEP_MULT x ATR
  for one candle or >= MULTI_MULT x ATR for 2-3 candles. The departure must CLOSE beyond the
  base's whole range (above its highest wick for demand, below its lowest wick for supply).
- Demand (up departure): top (proximal) = highest base body, bottom (distal) = lowest wick
  of the base AND the departure candles.
  Supply (down departure): bottom (proximal) = lowest base body, top (distal) = highest wick
  of the base and the departure candles.
  If that is thinner than MIN_H x ATR, the proximal line moves to the base's wick.
  Zones thinner than MIN_H x ATR or taller than MAX_H x ATR are not used.
- Leg-out: a zone only becomes active once price has moved LEG_OUT x zone height away from
  it (at least 1 ATR). If price comes back into it before that, the zone is dropped.
- A zone is broken when a candle CLOSES beyond its distal line, and is "fresh" until price
  first touches it.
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
MAX_BASE = 8
MAX_DEP = 3          # departure may be up to 3 candles
MULTI_MULT = 2.0     # combined move of a multi-candle departure, x ATR
MIN_H = 0.3          # zone height limits, x ATR
MAX_H = 2.5
LEG_OUT = 2.0        # price must move this many zone heights away before the zone counts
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


def detect_zone(t, o, h, l, c, a, body):
    """Zone whose departure ends at candle t, or None. Returns dict(kind, top, bottom, base0,
    dep_start, dep, nb) - see the rules at the top of this file."""
    if np.isnan(a[t]) or c[t] == o[t]:
        return None
    up = c[t] > o[t]
    for k in range(1, MAX_DEP + 1):
        s = t - k + 1
        if s < 1:
            return None
        if (c[s] > o[s]) != up or c[s] == o[s]:
            return None                      # departure candles must all have the same colour
        nb = 0                               # base = the run of small candles before the departure
        for i in range(1, MAX_BASE + 1):
            j = s - i
            if j < 0 or np.isnan(a[j]) or body[j] > BASE_MULT * a[j]:
                break
            nb += 1
        if nb == 0:
            continue                          # maybe a longer departure has a base before it
        b0, b1 = s - nb, s - 1
        move = abs(c[t] - c[b1])             # from the base's last close: gaps count
        if move < (DEP_MULT if k == 1 else MULTI_MULT) * a[t]:
            continue
        bh, bl = h[b0:s].max(), l[b0:s].min()
        if (up and c[t] <= bh) or (not up and c[t] >= bl):
            continue                          # did not leave the base
        body_hi = np.maximum(o[b0:s], c[b0:s]).max()
        body_lo = np.minimum(o[b0:s], c[b0:s]).min()
        if up:
            top, bottom = body_hi, min(bl, l[s:t + 1].min())
            if top - bottom < MIN_H * a[t]:
                top = bh
        else:
            top, bottom = max(bh, h[s:t + 1].max()), body_lo
            if top - bottom < MIN_H * a[t]:
                bottom = bl
        height = top - bottom
        if height < MIN_H * a[t] or height > MAX_H * a[t]:
            return None
        return dict(kind="demand" if up else "supply", top=float(top), bottom=float(bottom),
                    base0=b0, dep_start=s, dep=move / a[t], nb=nb)
    return None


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
    zones = []  # active zones: dict(kind, top, bottom, created, touched)
    pending = []  # zones waiting for price to move away (leg-out)
    used_bases = set()
    events = []
    ended = []
    next_id = [0]

    def end_zone(z, t, broken):
        zones.remove(z)
        if z.get("signalled"):
            ended.append(dict(kind=z["kind"], top=z["top"], bottom=z["bottom"], created=z["created"],
                              start=z.get("start", z["created"]), end=t, broken=broken))

    for t in range(n):
        # 0) pending zones: activate once price has moved far enough away, drop if it came back
        for z in list(pending):
            if t <= z["created"]:
                continue
            need = max(LEG_OUT * (z["top"] - z["bottom"]), z["atr"])
            if z["kind"] == "demand":
                back, away = l[t] <= z["top"], h[t] >= z["top"] + need
            else:
                back, away = h[t] >= z["bottom"], l[t] <= z["bottom"] - need
            if back:
                pending.remove(z)
            elif away:
                pending.remove(z)
                z["created"] = t           # the zone counts from here
                zones.append(z)
                same = [x for x in zones if x["kind"] == z["kind"]]
                if len(same) > MAX_ZONES:
                    end_zone(same[0], t, False)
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
        d = detect_zone(t, o, h, l, c, a, body)
        if d is None or d["base0"] in used_bases:
            continue
        used_bases.add(d["base0"])
        z = dict(kind=d["kind"], top=d["top"], bottom=d["bottom"], created=t, touched=False,
                 atr=float(a[t]), dep=d["dep"], nb=d["nb"], start=d["base0"])
        # skip if it repeats a zone just made from (nearly) the same base
        if any(x["kind"] == z["kind"] and x["created"] >= t - (MAX_DEP + MAX_BASE)
               and x["bottom"] <= z["top"] and z["bottom"] <= x["top"] for x in zones + pending):
            continue
        next_id[0] += 1
        z["id"] = next_id[0]
        pending.append(z)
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
