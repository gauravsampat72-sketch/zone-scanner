"""Volume footprint from Angel One's live feed (used by live.py), and footprint BUY/SELL
signals at demand/supply zones for every F&O stock.

Angel's feed has no trade-by-trade data, so the footprint is approximate:
- every tick carries the day's total traded volume; the increase since the previous tick
  is the volume traded since then, placed at the current price
- it counts as buying if the price ticked up, selling if it ticked down
  (an unchanged price keeps the last direction) - the usual "tick rule"
Prices are grouped into levels of `st` rupees (about 0.05% of the price).

Saved per stock in store/fp/<STOCK>.json (kept by the GitHub cache, last 3 trading days):
  {"days": {"2026-12-21": {"st": 0.5, "c": [[t, v, d, lo, b0, s0, b1, s1, ...], ...]}}}
  t = candle start (IST clock written as UTC seconds, like the chart files), v = volume,
  d = delta (buy - sell), lo = lowest level number (price = level * st), then buy/sell
  volume per level from lo upward.

Signal (checked when each 5-minute candle closes), price inside a fresh zone:
  BUY at demand  - absorption: heavy selling at the candle's lows but it closes in the
                   upper part (buyers soaked it up), or
                 - delta flip: previous candle sold, this one bought (delta >= 15% of volume)
                   and closed green;
                 and volume at least 1.5x the normal volume for that time of day.
  SELL at supply - the mirror image.
"""
import json
import os
import threading
from datetime import datetime, timedelta
from urllib.parse import quote

FP_DIR = os.path.join("store", "fp")
SIGNALS_FILE = os.path.join(FP_DIR, "_signals.json")
KEEP_DAYS = 3
HIST_DIR = os.path.join("store", "fp_hist")   # compact per-candle history for backtests
HIST_DAYS = 120                                # calendar days kept
STEPS = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100]
GAP_SECONDS = 30            # no tick for this long: the volume in between has unknown direction
RVOL_MIN = 1.5
EDGE = 0.003                # 0.3% allowance around a zone's edges
SL_BUFFER = 0.0025          # stop 0.25% beyond the zone / candle extreme


def step_for(price):
    target = price * 0.0005
    for s in STEPS:
        if s >= target:
            return s
    return STEPS[-1]


def epoch(dt):
    return int((dt - datetime(1970, 1, 1)).total_seconds())


def short(n):
    a = abs(n)
    s = f"{a / 1e7:.2f}Cr" if a >= 1e7 else f"{a / 1e5:.1f}L" if a >= 1e5 else f"{a / 1e3:.1f}k" if a >= 1e3 else f"{a:.0f}"
    return ("-" if n < 0 else "+") + s


def rnd(x, q=0.05):
    return round(round(x / q) * q, 2)


class Candle:
    __slots__ = ("o", "h", "l", "c", "v", "d", "lv")

    def __init__(self, px):
        self.o = self.h = self.l = self.c = px
        self.v = 0
        self.d = 0
        self.lv = {}                       # level -> [buy, sell]

    def row(self, t):
        out = [t, int(self.v), int(self.d)]
        if not self.lv:
            return out + [0]
        lo, hi = min(self.lv), max(self.lv)
        out.append(lo)
        for k in range(lo, hi + 1):
            b, s = self.lv.get(k, (0, 0))
            out += [int(b), int(s)]
        return out


def parse_row(r):
    """[t, v, d, lo, b, s, ...] -> (t, v, d, {level: [b, s]})"""
    t, v, d, lo = r[0], r[1], r[2], r[3]
    lv = {}
    for i in range(4, len(r) - 1, 2):
        if r[i] or r[i + 1]:
            lv[lo + (i - 4) // 2] = [r[i], r[i + 1]]
    return t, v, d, lv


class Footprint:
    def __init__(self, names, now_fn, send, active, url=""):
        self.names = names                 # all stock names
        self.now = now_fn
        self.send = send                   # send(text) -> Telegram
        self.active = active               # active() -> may this process record/send signals now
        self.url = url
        self.lock = threading.Lock()
        self.today = now_fn().strftime("%Y-%m-%d")
        self.st = {}                       # name -> level size today
        self.c = {}                        # name -> {t: Candle} today (live)
        self.base = {}                     # name -> {t: row} today, from before this process started
        self.prior = {}                    # name -> {date: {"st", "c"}} earlier days
        self.tick = {}                     # name -> [prev_vol, prev_ltp, dir, last_ts]
        self.book = {}                     # name -> (total buy qty, total sell qty)
        self.avg = {}                      # name -> {"HH:MM": normal 5-min volume}
        self.zones = {}                    # name -> {key: (tf, kind, bottom, top)}
        self.done = {}                     # name -> set of evaluated candle times
        self.fired = set()                 # zone keys that already gave a footprint signal
        self.signals = {}                  # date -> [signal dicts]
        self._load_store()

    # ---------- saved data ----------
    def _load_store(self):
        os.makedirs(FP_DIR, exist_ok=True)
        for name in self.names:
            try:
                with open(os.path.join(FP_DIR, f"{name.replace('/', '_')}.json")) as f:
                    days = json.load(f).get("days", {})
            except Exception:
                continue
            self._take_days(name, days)
        try:
            with open(SIGNALS_FILE) as f:
                self.signals = json.load(f)
        except Exception:
            self.signals = {}
        for s in self.signals.get(self.today, []):
            self.fired.add(s.get("key", ""))

    def _take_days(self, name, days):
        for day, rec in days.items():
            if day == self.today:
                self.st.setdefault(name, rec.get("st"))
                b = self.base.setdefault(name, {})
                for r in rec.get("c", []):
                    if r[0] not in b or r[1] > b[r[0]][1]:
                        b[r[0]] = r
            elif day < self.today:
                self.prior.setdefault(name, {}).setdefault(day, rec)

    def load_published(self, get_json):
        """Today's footprint published earlier (e.g. by the morning session) - fills the
        candles from before this process started. get_json(path) -> dict or None."""
        from concurrent.futures import ThreadPoolExecutor

        def one(name):
            d = get_json(f"data/{quote(name)}/fp.json")
            if d:
                with self.lock:
                    self._take_days(name, d.get("days", {}))
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(one, self.names))
        idx = get_json("data/index.json") or {}
        with self.lock:
            have = {s.get("key") for s in self.signals.get(self.today, [])}
            for s in idx.get("fps", []):
                if s.get("date") == self.today and s.get("key") not in have:
                    self.signals.setdefault(self.today, []).append(s)
                    self.fired.add(s.get("key", ""))

    def load_avgs(self, load_store):
        """Normal 5-minute volume for each time of day (last 10 trading days)."""
        for name in self.names:
            try:
                df = load_store(name, "5")
                df = df[df["volume"] > 0]
                if df.empty:
                    continue
                dates = sorted(set(df.index.normalize()))[-10:]
                df = df[df.index.normalize().isin(dates)]
                g = df.groupby(df.index.strftime("%H:%M"))["volume"].mean()
                self.avg[name] = {k: float(v) for k, v in g.items()}
            except Exception:
                continue

    def save_history(self):
        """Compact footprint per 5-minute candle, kept HIST_DAYS for later backtests:
        {date: [[t, v, d, buy_low, sell_low, buy_high, sell_high], ...]} where low/high =
        the bottom/top third of the candle's traded price range."""
        os.makedirs(HIST_DIR, exist_ok=True)
        cutoff = (datetime.strptime(self.today, "%Y-%m-%d") - timedelta(days=HIST_DAYS)).strftime("%Y-%m-%d")
        with self.lock:
            todays = {}
            for name in set(self.c) | set(self.base):
                rows = {t: parse_row(r) for t, r in self.base.get(name, {}).items()}
                for t, cd in self.c.get(name, {}).items():
                    if t not in rows or cd.v >= rows[t][1]:
                        rows[t] = (t, cd.v, cd.d, dict(cd.lv))
                todays[name] = rows
        for name, rows in todays.items():
            out = []
            for t in sorted(rows):
                _, v, d, lv = rows[t]
                if not lv:
                    out.append([t, int(v), int(d), 0, 0, 0, 0])
                    continue
                lo, hi = min(lv), max(lv)
                span = hi - lo
                bl = sl = bh = sh = 0
                for k, (b, s_) in lv.items():
                    if span and k <= lo + span / 3:
                        bl += b; sl += s_
                    if span and k >= hi - span / 3:
                        bh += b; sh += s_
                out.append([t, int(v), int(d), int(bl), int(sl), int(bh), int(sh)])
            path = os.path.join(HIST_DIR, f"{name.replace('/', '_')}.json")
            try:
                with open(path) as f:
                    hist = json.load(f)
            except Exception:
                hist = {}
            hist[self.today] = out
            hist = {k: v for k, v in hist.items() if k >= cutoff}
            with open(path + ".tmp", "w") as f:
                json.dump(hist, f, separators=(",", ":"))
            os.replace(path + ".tmp", path)

    def save(self):
        with self.lock:
            out = {}
            for name in set(self.c) | set(self.base) | set(self.prior):
                today = dict(self.base.get(name, {}))
                for t, cd in self.c.get(name, {}).items():
                    r = cd.row(t)
                    if t not in today or r[1] >= today[t][1]:
                        today[t] = r
                days = dict(self.prior.get(name, {}))
                if today:
                    days[self.today] = {"st": self.st.get(name), "c": [today[t] for t in sorted(today)]}
                keep = sorted(days)[-KEEP_DAYS:]
                out[name] = {"days": {k: days[k] for k in keep}}
            sig = {k: v for k, v in self.signals.items() if k >= (datetime.strptime(self.today, "%Y-%m-%d")
                                                                     - timedelta(days=HIST_DAYS)).strftime("%Y-%m-%d")}
        for name, data in out.items():
            path = os.path.join(FP_DIR, f"{name.replace('/', '_')}.json")
            with open(path + ".tmp", "w") as f:
                json.dump(data, f, separators=(",", ":"))
            os.replace(path + ".tmp", path)
        with open(SIGNALS_FILE + ".tmp", "w") as f:
            json.dump(sig, f, separators=(",", ":"))
        os.replace(SIGNALS_FILE + ".tmp", SIGNALS_FILE)

    # ---------- ticks ----------
    def on_tick(self, name, ts, bucket, ltp, vol, tbq=None, tsq=None):
        """Returns the volume traded since the previous tick (0 if unknown)."""
        if tbq is not None:
            self.book[name] = (tbq, tsq)
        st_ = self.tick.get(name)
        if st_ is None or vol is None:
            if vol is not None:
                self.tick[name] = [vol, ltp, 0, ts]
            return 0
        prev_vol, prev_ltp, direction, last_ts = st_
        dv = vol - prev_vol
        if ltp > prev_ltp:
            direction = 1
        elif ltp < prev_ltp:
            direction = -1
        st_[:] = [vol, ltp, direction, ts]
        if dv <= 0:
            return 0
        t = epoch(bucket)
        with self.lock:
            st = self.st.get(name)
            if not st:
                st = self.st[name] = step_for(ltp)
            cs = self.c.setdefault(name, {})
            cd = cs.get(t)
            if cd is None:
                cd = cs[t] = Candle(ltp)
            cd.h = max(cd.h, ltp)
            cd.l = min(cd.l, ltp)
            cd.c = ltp
            cd.v += dv
            if (ts - last_ts).total_seconds() > GAP_SECONDS:
                return dv                  # direction unknown after a pause: volume only
            lvl = cd.lv.setdefault(int(round(ltp / st)), [0, 0])
            if direction > 0:
                lvl[0] += dv
                cd.d += dv
            elif direction < 0:
                lvl[1] += dv
                cd.d -= dv
            else:
                lvl[0] += dv / 2
                lvl[1] += dv / 2
        return dv

    # ---------- zones ----------
    def update_zones(self, zones_all):
        """zones_all: {name: [[tf, k, bottom, top, start], ...]} fresh zones from the latest build.
        Zones stay watched for the rest of the day (a zone stops being 'fresh' once price
        enters it, which is exactly when the footprint matters)."""
        with self.lock:
            for name, zl in zones_all.items():
                z = self.zones.setdefault(name, {})
                for tf, k, b, t, s in zl:
                    z.setdefault(f"{name}|{tf}|{k}|{b}|{t}|{s}", (tf, "demand" if k == "d" else "supply", b, t))

    # ---------- signals ----------
    def check_closed(self):
        """Evaluate 5-minute candles that have closed (called every couple of seconds)."""
        now = self.now()
        if now.strftime("%Y-%m-%d") != self.today:
            return
        mins = now.hour * 60 + now.minute
        open_ = 9 * 60 + 15
        if mins < open_ + 5:
            return
        cur = open_ + min((mins - open_) // 5 * 5, 6 * 60 + 10)      # start of the forming candle
        if (now - now.replace(minute=0, second=0, microsecond=0)).total_seconds() % 300 < 3:
            return                          # give the last ticks of the closed candle a moment
        cutoff = epoch(now.replace(hour=cur // 60, minute=cur % 60, second=0, microsecond=0))
        if mins >= 15 * 60 + 30:
            cutoff = epoch(now.replace(hour=15, minute=30, second=0, microsecond=0))
        todo = []
        with self.lock:
            for name, cs in self.c.items():
                done = self.done.setdefault(name, set())
                for t in sorted(cs):
                    if t < cutoff and t not in done:
                        done.add(t)
                        todo.append((name, t))
        for name, t in todo:
            try:
                self.evaluate(name, t)
            except Exception as e:
                print("footprint check failed:", name, e, flush=True)

    def _candle(self, name, t):
        cd = self.c.get(name, {}).get(t)
        if cd is not None:
            return cd.v, cd.d, cd.o, cd.h, cd.l, cd.c, cd.lv
        r = self.base.get(name, {}).get(t)
        if r is not None:
            _, v, d, lv = parse_row(r)
            return v, d, None, None, None, None, lv
        return None

    def normal_volume(self, name, t):
        slot = datetime.utcfromtimestamp(t).strftime("%H:%M")
        a = self.avg.get(name, {}).get(slot)
        if a:
            return a
        earlier = [cd.v for tt, cd in self.c.get(name, {}).items() if tt < t]
        return sum(earlier) / len(earlier) if len(earlier) >= 3 else None

    def evaluate(self, name, t):
        with self.lock:
            zs = list(self.zones.get(name, {}).items())
            if not zs:
                return
            cd = self.c.get(name, {}).get(t)
            if cd is None or cd.v <= 0 or cd.h <= cd.l:
                return
            o, h, l, c, v, d, lv = cd.o, cd.h, cd.l, cd.c, cd.v, cd.d, dict(cd.lv)
            st = self.st.get(name) or step_for(c)
            prev = self._candle(name, t - 300)
            book = self.book.get(name)
        normal = self.normal_volume(name, t)
        rvol = v / normal if normal else None
        r = h - l
        low_cut, high_cut = l + r / 3, h - r / 3
        sell_low = sum(x[1] for k, x in lv.items() if k * st <= low_cut)
        buy_low = sum(x[0] for k, x in lv.items() if k * st <= low_cut)
        buy_high = sum(x[0] for k, x in lv.items() if k * st >= high_cut)
        sell_high = sum(x[1] for k, x in lv.items() if k * st >= high_cut)
        prev_d = prev[1] if prev else None

        hits = {"demand": [], "supply": []}
        broken = []
        for key, (tf, kind, b, top) in zs:
            if kind == "demand":
                if c < b * (1 - EDGE):
                    broken.append(key)                     # closed clearly below: zone failed
                elif l <= top * (1 + 0.001) and c >= b:
                    hits["demand"].append((key, tf, b, top))
            else:
                if c > top * (1 + EDGE):
                    broken.append(key)
                elif h >= b * (1 - 0.001) and c <= top:
                    hits["supply"].append((key, tf, b, top))
        if broken:
            with self.lock:
                for k in broken:
                    self.zones.get(name, {}).pop(k, None)

        for kind, zl in hits.items():
            zl = [z for z in zl if z[0] not in self.fired]
            if not zl:
                continue
            buy = kind == "demand"
            why = None
            if buy:
                if sell_low >= 0.25 * v and sell_low >= 1.3 * buy_low and c >= l + 0.6 * r:
                    why = f"sellers absorbed at the lows ({sell_low / v:.0%} of volume sold there), closed near the high"
                elif d >= 0.15 * v and c > o and prev_d is not None and prev_d < 0:
                    why = f"delta flipped to buying ({short(prev_d)} → {short(d)}), green candle"
            else:
                if buy_high >= 0.25 * v and buy_high >= 1.3 * sell_high and c <= h - 0.6 * r:
                    why = f"buyers absorbed at the highs ({buy_high / v:.0%} of volume bought there), closed near the low"
                elif d <= -0.15 * v and c < o and prev_d is not None and prev_d > 0:
                    why = f"delta flipped to selling ({short(prev_d)} → {short(d)}), red candle"
            if not why or rvol is None or rvol < RVOL_MIN:
                continue
            if not self.active():
                continue
            order = {"D": 0, "125m": 1, "75m": 2, "60m": 3, "25m": 4, "15m": 5}
            zl.sort(key=lambda z: order.get(z[1], 9))
            key, tf, b, top = zl[0]
            if buy:
                sl = rnd(min(l, b) * (1 - SL_BUFFER))
                tg = rnd(c + 2 * (c - sl))
            else:
                sl = rnd(max(h, top) * (1 + SL_BUFFER))
                tg = rnd(c - 2 * (sl - c))
            start = datetime.utcfromtimestamp(t)
            bk = round(book[0] / book[1], 2) if book and book[1] else None
            sig = {"date": self.today, "key": key, "s": name, "tf": tf, "k": kind[0], "b": b, "t": top,
                   "e": t, "at": (start + timedelta(minutes=5)).strftime("%H:%M"), "why": why,
                   "rv": round(rvol, 1), "dl": int(d), "c": round(c, 2), "sl": sl, "tg": tg, "bk": bk,
                   "also": sorted({z[1] for z in zl[1:]} - {tf})}
            with self.lock:
                for z in zl:
                    self.fired.add(z[0])
                self.signals.setdefault(self.today, []).append(sig)
            also = f" (also {', '.join(sig['also'])})" if sig["also"] else ""
            link = f"\n{self.url}#{quote(name)}/15m" if self.url else ""
            self.send(f"{'🟢 FOOTPRINT BUY' if buy else '🔴 FOOTPRINT SELL'} · {name}\n"
                      f"{tf} {kind} {b:,.2f}–{top:,.2f}{also}\n"
                      f"5m candle {start:%H:%M}–{start + timedelta(minutes=5):%H:%M}: {why}\n"
                      f"volume {rvol:.1f}× normal · delta {short(d)}"
                      + (f" · order book buy/sell {bk}" if bk else "") +
                      f"\nclose {c:,.2f} · SL {sl:,.2f} · 2R target {tg:,.2f}{link}")
