"""Zone scanner: all NSE F&O stocks (cash prices), 15/25/60/75/125 min + daily.

History kept in store/ (restored from the GitHub Actions cache each run):
  15-minute candles, 3 years  -> 15m (2y), 60m (3y), 75m (3y) charts
  5-minute candles,  2 years  -> 25m (2y), 125m (2y) charts
  daily candles,     5 years  -> daily chart
Each run adds only the newest candles. Older history is filled in by "backfill",
which runs on manual runs and weekends (Angel One allows ~90-180 days per request).

Each run then:
- finds fresh demand/supply zone touches and sends them to Telegram (once each)
- writes chart files for the phone app into site/data/
Credentials come from environment variables (GitHub Secrets).
"""
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd
import pyotp
import requests
from SmartApi import SmartConnect

from zones import analyze_full, resample_intraday

IST = ZoneInfo("Asia/Kolkata")
SCRIP_MASTER = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
STATE_FILE = "state.json"
STORE = "store"
SITE_DATA = os.path.join("site", "data")
COLS = ["open", "high", "low", "close", "volume"]

# source data: Angel interval, days per request, days of history to keep
SOURCES = {
    "15": ("FIFTEEN_MINUTE", 170, 3 * 365 + 10),
    "5": ("FIVE_MINUTE", 85, 2 * 365 + 10),
}
DAILY_DAYS = 5 * 365
# chart timeframe -> (source, minutes, years of history shown)
TIMEFRAMES = {"15m": ("15", 15, 2), "25m": ("5", 25, 2), "60m": ("15", 60, 3),
              "75m": ("15", 75, 3), "125m": ("5", 125, 2)}
INDICES = {}   # to add indices: {"NIFTY": "99926000", "BANKNIFTY": "99926009"}
NEAR = 0.01                 # "near a zone" = within 1%
RATE = 1.0                  # API requests per second (Angel limit: 3/s)
BACKFILL_MAX_REQUESTS = int(os.environ.get("BACKFILL_MAX_REQUESTS", "1500"))
BACKFILL_MINUTES = float(os.environ.get("BACKFILL_MINUTES", "24"))


def env(name, required=True):
    v = os.environ.get(name, "").strip()
    if not v and required:
        sys.exit(f"Missing secret: {name}")
    return v


def app_url():
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    if "/" not in repo:
        return ""
    owner, name = repo.split("/", 1)
    return f"https://{owner.lower()}.github.io/{name}/"


_bot_name = [None]


def bot_username():
    """The Telegram bot's @username (for the app's 'send watchlist' button)."""
    if _bot_name[0] is None:
        try:
            r = requests.get(f"https://api.telegram.org/bot{env('TG_BOT_TOKEN')}/getMe", timeout=20).json()
            _bot_name[0] = (r.get("result") or {}).get("username", "")
        except Exception:
            _bot_name[0] = ""
    return _bot_name[0]


def telegram(text):
    """Send to Telegram. A network hiccup is retried and never stops the scan."""
    token, chat = env("TG_BOT_TOKEN"), env("TG_CHAT_ID")
    for i in range(0, len(text), 3900):
        for attempt in range(3):
            try:
                requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                              data={"chat_id": chat, "text": text[i:i + 3900],
                                    "disable_web_page_preview": "true"}, timeout=30)
                break
            except Exception as e:
                if attempt == 2:
                    print("telegram send failed:", e, flush=True)
                else:
                    time.sleep(3 * (attempt + 1))


def login():
    api = SmartConnect(api_key=env("ANGEL_API_KEY"))
    totp = pyotp.TOTP(env("ANGEL_TOTP_SECRET")).now()
    res = api.generateSession(env("ANGEL_CLIENT_CODE"), env("ANGEL_PIN"), totp)
    if not res or not res.get("status"):
        telegram(f"Zone scanner: Angel One login failed - {res}")
        sys.exit("Login failed")
    data = res.get("data") or {}
    api.feed = data.get("feedToken") or (api.getfeedToken() if hasattr(api, "getfeedToken") else "")
    api.jwt = data.get("jwtToken", "")
    return api


def fno_stocks():
    """NSE cash tokens for every stock that has futures (FUTSTK) on NFO."""
    data = requests.get(SCRIP_MASTER, timeout=120).json()
    fno = {d["name"] for d in data if d.get("exch_seg") == "NFO" and d.get("instrumenttype") == "FUTSTK"}
    out = {}
    for d in data:
        if d.get("exch_seg") == "NSE" and d.get("symbol", "").endswith("-EQ") and d.get("name") in fno:
            out[d["name"]] = d["token"]
    out = dict(sorted(out.items()))
    return {**INDICES, **out}      # indices first in the list


# ---------- rate-limited candle fetching ----------
_lock = threading.Lock()
_next_slot = [0.0]
request_count = [0]
rate_pauses = [0]
errors = []


def _wait_slot():
    with _lock:
        now = time.monotonic()
        slot = max(now, _next_slot[0])
        _next_slot[0] = slot + 1.0 / RATE
        request_count[0] += 1
    time.sleep(max(0.0, slot - time.monotonic()))


def _pause_all(seconds):
    """Push the shared request clock forward so no thread sends anything for a while."""
    with _lock:
        _next_slot[0] = max(_next_slot[0], time.monotonic() + seconds)
    rate_pauses[0] += 1


def fetch(api, token, interval, start, end):
    """Candles between start and end. Returns (DataFrame, ok). ok=False means the call failed."""
    params = {"exchange": "NSE", "symboltoken": token, "interval": interval,
              "fromdate": start.strftime("%Y-%m-%d %H:%M"), "todate": end.strftime("%Y-%m-%d %H:%M")}
    for attempt in range(5):
        _wait_slot()
        try:
            res = api.getCandleData(params)
        except Exception as e:
            if len(errors) < 5:
                errors.append(f"{type(e).__name__}: {str(e)[:120]}")
            if "access rate" in str(e):
                _pause_all(3 + attempt * 2)      # Angel says too fast: everyone waits, then retry
            else:
                time.sleep(2 + attempt * 3)
            continue
        if not (res and res.get("status")) and len(errors) < 5:
            errors.append(str((res or {}).get("message") or (res or {}).get("errorcode") or res)[:120])
        if res and res.get("status"):
            rows = res.get("data") or []
            if not rows:
                return pd.DataFrame(columns=COLS), True
            df = pd.DataFrame(rows, columns=["time"] + COLS)
            df["time"] = pd.to_datetime(df["time"]).dt.tz_convert(IST).dt.tz_localize(None)
            return df.set_index("time").astype(float), True
        time.sleep(2 + attempt * 3)  # rate-limit or server error: wait and retry
    return pd.DataFrame(columns=COLS), False


# ---------- history store ----------
def store_path(name, src):
    return os.path.join(STORE, f"{name.replace('/', '_')}.{src}.pkl.gz")


def load_store(name, src):
    try:
        return pd.read_pickle(store_path(name, src))
    except Exception:
        return pd.DataFrame(columns=COLS)


def save_store(name, src, df):
    path = store_path(name, src)
    tmp = path + ".tmp.gz"
    df.to_pickle(tmp)
    os.replace(tmp, path)      # never leave a half-written file for a reader


def merge(old, new, keep_days, now):
    if new.empty:
        df = old
    elif old.empty:
        df = new
    else:
        df = pd.concat([old, new])
        df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()
    return df[df.index >= now - timedelta(days=keep_days)]


def update_stock(api, name, token, now, today, meta, refresh_daily):
    """Add the newest candles to this stock's stores. Returns the number of failed calls.
    Normally one request per stock: new 5-minute candles, from which the 15-minute
    store is also built (15-minute data is fetched only when the 15 store lags behind)."""
    failed = 0
    interval5, chunk5, keep5 = SOURCES["5"]
    df5 = load_store(name, "5")
    start5 = now - timedelta(days=chunk5) if df5.empty else max(df5.index[-1] - timedelta(days=2),
                                                                 now - timedelta(days=chunk5))
    new5, ok5 = fetch(api, token, interval5, start5, now)
    failed += not ok5
    save_store(name, "5", merge(df5, new5, keep5, now))

    interval15, chunk15, keep15 = SOURCES["15"]
    df15 = load_store(name, "15")
    if ok5 and not new5.empty and not df15.empty and df15.index[-1] >= start5 - timedelta(days=1):
        new15 = resample_intraday(new5, 15, now)
        new15 = new15[new15.index >= start5 + timedelta(minutes=15)]   # first bucket may be partial
    else:
        start15 = now - timedelta(days=chunk15) if df15.empty else max(df15.index[-1] - timedelta(days=2),
                                                                       now - timedelta(days=chunk15))
        new15, ok15 = fetch(api, token, interval15, start15, now)
        failed += not ok15
    save_store(name, "15", merge(df15, new15, keep15, now))

    if refresh_daily:
        new, ok = fetch(api, token, "ONE_DAY", now - timedelta(days=DAILY_DAYS), now)
        failed += not ok
        if ok and not new.empty:
            save_store(name, "D", new[new.index.normalize() < pd.Timestamp(today)])
    return failed


def backfill(api, stocks, now, meta, deadline):
    """Fetch older history, one chunk at a time, until each store reaches its target."""
    start_count = request_count[0]

    def out_of_budget():
        return time.monotonic() > deadline or request_count[0] - start_count >= BACKFILL_MAX_REQUESTS

    def one_stock(item):
        name, token = item
        for src, (interval, chunk, keep) in SOURCES.items():
            key = f"{name}|{src}"
            fails = 0
            while not meta["complete"].get(key) and fails < 2:
                if out_of_budget():
                    return
                df = load_store(name, src)
                target = now - timedelta(days=keep - 5)
                if df.empty:
                    break
                if df.index[0] <= target:
                    meta["complete"][key] = True
                    break
                end = df.index[0] - timedelta(minutes=1)
                old, ok = fetch(api, token, interval, end - timedelta(days=chunk), end)
                if not ok:
                    fails += 1
                    continue
                if old.empty:
                    meta["complete"][key] = True   # Angel One has no older data
                    break
                save_store(name, src, merge(df, old, keep, now))

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(one_stock, stocks.items()))


# ---------- outputs ----------
def today_candle(df5, today):
    d = df5[df5.index.normalize() == pd.Timestamp(today)]
    if d.empty:
        return pd.DataFrame(columns=COLS)
    return pd.DataFrame({"open": [d["open"].iloc[0]], "high": [d["high"].max()], "low": [d["low"].min()],
                         "close": [d["close"].iloc[-1]], "volume": [d["volume"].sum()]},
                        index=[pd.Timestamp(today)])


def epoch(ts):
    # IST wall-clock time written as if it were UTC; the app reads it back the same way
    return int((ts - pd.Timestamp("1970-01-01")).total_seconds())


def chart_file(df, zones, events, ended):
    """Compact chart file (v2). Prices are whole numbers of q (0.05 = NSE tick, else 0.01),
    each candle stored as o,h,l,c minus the previous close; times as minute gaps."""
    px = df[["open", "high", "low", "close"]].to_numpy(dtype=float)
    q = 0.05 if abs(px * 20 - (px * 20).round()).max() < 1e-6 else 0.01
    ticks = (px / q).round().astype(int)
    prev = 0
    flat = []
    for o, h, l, c in ticks.tolist():
        flat += [o - prev, h - prev, l - prev, c - prev]
        prev = c
    secs = [epoch(t) for t in df.index]
    return {
        "v": 2, "q": q, "t0": secs[0],
        "dt": [(b - a) // 60 for a, b in zip(secs, secs[1:])],
        "p": flat,
        "z": [{"k": z["kind"][0], "t": round(float(z["top"]), 2), "b": round(float(z["bottom"]), 2),
               "s": epoch(df.index[z.get("start", z["created"])]), "x": bool(z["touched"])} for z in zones],
        # zones that gave a signal and later ended (broken = closed beyond): drawn dotted
        "zb": [{"k": z["kind"][0], "t": round(float(z["top"]), 2), "b": round(float(z["bottom"]), 2),
                "s": epoch(df.index[z.get("start", z["created"])]), "e": epoch(df.index[z["end"]]),
                "br": z["broken"]}
               for z in ended],
        # buy/sell marks: [time, "B"/"S", "t" touch / "f" false breakout, stop]
        "g": [[epoch(df.index[e["i"]]), e["side"], e["type"][0], round(e["stop"], 2)] for e in events],
    }


def zone_status(px, zones, tf):
    out = []
    for z in zones:
        if z["touched"]:
            continue
        if z["bottom"] <= px <= z["top"]:
            out.append([tf, z["kind"][0], "in"])
        else:
            dist = (px - z["top"]) / px if z["kind"] == "demand" else (z["bottom"] - px) / px
            if 0 <= dist <= NEAR:
                out.append([tf, z["kind"][0], "near"])
    return out


LIVE_FILE = "live_candles.json"
STOCKS_FILE = "stocks.json"


def load_live():
    try:
        with open(LIVE_FILE) as f:
            data = json.load(f)
    except Exception:
        return {}
    out = {}
    for name, rows in data.get("c", {}).items():
        if rows:
            df = pd.DataFrame([(r[1:6] + [0])[:5] for r in rows], columns=COLS,
                              index=pd.to_datetime([r[0] for r in rows])).astype(float)
            out[name] = df
    print(f"live candles: {len(out)} stocks, {data.get('ticks', 0)} ticks, written {data.get('written')}")
    return out


def merge_live(hist, live):
    """5-minute history + live candles. Where both have a candle: open from history,
    high/low combined, close from live (it is the newest)."""
    if live is None or live.empty:
        return hist
    if hist.empty or not isinstance(hist.index, pd.DatetimeIndex):
        return live
    common = live.index.intersection(hist.index)
    out = pd.concat([hist, live[~live.index.isin(common)]]).sort_index()
    if len(common):
        out.loc[common, "high"] = pd.concat([hist.loc[common, "high"], live.loc[common, "high"]], axis=1).max(axis=1)
        out.loc[common, "low"] = pd.concat([hist.loc[common, "low"], live.loc[common, "low"]], axis=1).min(axis=1)
        out.loc[common, "close"] = live.loc[common, "close"]
        out.loc[common, "volume"] = pd.concat([hist.loc[common, "volume"], live.loc[common, "volume"]],
                                              axis=1).max(axis=1)
    return out


def apply_live(src, live5, now):
    """Put today's live candles into the 5- and 15-minute data used for the charts."""
    if live5 is None or live5.empty:
        return src
    src = dict(src)
    src["5"] = merge_live(src["5"], live5)
    day_start = live5.index.min().normalize() + timedelta(minutes=9 * 60 + 15)
    der = resample_intraday(src["5"][src["5"].index >= day_start], 15, now + timedelta(days=1))
    der = der[der.index <= now]
    if not der.empty:
        h15 = src["15"]
        if h15.empty or not isinstance(h15.index, pd.DatetimeIndex):
            src["15"] = der
        else:
            src["15"] = pd.concat([h15[h15.index < der.index.min()], der])
    return src


def main():
    now = datetime.now(IST).replace(tzinfo=None)
    today = now.strftime("%Y-%m-%d")
    market_closed = now.hour * 60 + now.minute >= 15 * 60 + 30
    # older history is filled only when the market is closed, so market-hours scans stay quick
    market_hours = now.weekday() < 5 and 9 * 60 <= now.hour * 60 + now.minute < 15 * 60 + 50
    do_backfill = not market_hours
    t0 = time.monotonic()

    st = json.load(open(STATE_FILE)) if os.path.exists(STATE_FILE) else {}
    if st.get("date") != today:
        st = {"date": today, "sent": [], "signals": []}
    st.setdefault("signals", [])
    sent = set(st.get("sent", []))

    os.makedirs(STORE, exist_ok=True)
    meta_path = os.path.join(STORE, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta.setdefault("complete", {})
    refresh_daily = meta.get("daily_date") != today

    mode = os.environ.get("SCAN_MODE", "full")   # full | history | build
    live = {}
    if mode == "build":                           # no Angel calls: stored history + live candles
        stocks = json.load(open(STOCKS_FILE)) if os.path.exists(STOCKS_FILE) else fno_stocks()
        live = load_live()
    else:
        stocks = fetch_and_store(mode, now, today, meta, do_backfill, t0)
        if mode == "history":
            with open(meta_path, "w") as f:
                json.dump(meta, f)
            return
    save_merged = os.environ.get("SAVE_STORE") == "1"

    t_out = time.monotonic()
    # 3) zones, signals and chart files
    os.makedirs(SITE_DATA, exist_ok=True)
    url = app_url()
    lines, summary = [], {}
    problems = []
    zones_all = {}
    for name in stocks:
        try:                                  # one bad stock must never stop the others
            src = {s: load_store(name, s) for s in SOURCES}
            if name in live:
                src = apply_live(src, live[name], now)
                if save_merged:
                    for s_ in SOURCES:
                        save_store(name, s_, src[s_])
            output_stock(name, src, now, today, market_closed, sent, st, lines, summary, url, zones_all)
        except Exception as e:
            problems.append(f"{name}: {type(e).__name__}: {e}")
        try:
            publish_footprint(name)
        except Exception as e:
            problems.append(f"{name} footprint: {type(e).__name__}: {e}")
    if problems:
        print(f"{len(problems)} stocks skipped:", "; ".join(problems[:5]), flush=True)

    if lines:
        telegram(f"Zone signals {now:%d-%b %H:%M}\n\n" + "\n\n".join(lines))
    with open(os.path.join(SITE_DATA, "zones_all.json"), "w") as f:
        json.dump(zones_all, f, separators=(",", ":"))
    with open(os.path.join(SITE_DATA, "index.json"), "w") as f:
        json.dump({"u": now.strftime("%d-%b-%Y %H:%M"), "stocks": list(stocks), "tok": stocks, "bot": bot_username(),
                   "signals": st["signals"][::-1], "fps": footprint_signals(), "sum": summary}, f,
                  separators=(",", ":"))
    st["sent"] = sorted(sent)
    with open(STATE_FILE, "w") as f:
        json.dump(st, f)
    print(f"{len(lines)} new signals; charts took {time.monotonic() - t_out:.0f}s, total {time.monotonic() - t0:.0f}s")

    with open(meta_path, "w") as f:
        json.dump(meta, f)


def fetch_and_store(mode, now, today, meta, do_backfill, t0):
    api = login()
    stocks = fno_stocks()
    with open(STOCKS_FILE, "w") as f:
        json.dump(stocks, f)
    refresh_daily = meta.get("daily_date") != today

    # 1) newest candles for every stock
    # Angel answers slowly, so several requests wait at once; RATE still caps requests per second
    done = [0]

    def one(kv):
        f = update_stock(api, kv[0], kv[1], now, today, meta, refresh_daily)
        done[0] += 1
        if done[0] % 50 == 0:
            print(f"  {done[0]} stocks updated, {request_count[0]} requests, {time.monotonic() - t0:.0f}s", flush=True)
        return f

    with ThreadPoolExecutor(max_workers=8) as pool:
        failed = sum(pool.map(one, stocks.items()))
    if refresh_daily:
        meta["daily_date"] = today
    print(f"updated {len(stocks)} stocks, {request_count[0]} requests, {failed} failed calls, "
          f"{rate_pauses[0]} rate pauses "
          f"in {time.monotonic() - t0:.0f}s")
    if errors:
        print("sample API errors:", errors)

    # 2) older history (manual runs and weekends only, to stay inside Angel One's hourly limit)
    if do_backfill and mode == "full":
        before = request_count[0]
        backfill(api, stocks, now, meta, t0 + BACKFILL_MINUTES * 60)
        left = sum(1 for n in stocks for s in SOURCES if not meta["complete"].get(f"{n}|{s}"))
        print(f"backfill: {request_count[0] - before} requests, {left} of {len(stocks) * len(SOURCES)} histories still filling")
        if left:
            print("Run the workflow again to continue filling history.")

    return stocks


FP_DIR = os.path.join(STORE, "fp")


def publish_footprint(name):
    """Copy the stock's footprint (written by live.py into the store) to the app's data."""
    src = os.path.join(FP_DIR, f"{name.replace('/', '_')}.json")
    if not os.path.exists(src):
        return
    with open(src) as f:
        data = f.read()
    folder = os.path.join(SITE_DATA, name)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "fp.json"), "w") as f:
        f.write(data)


def footprint_signals(days=5):
    """Footprint BUY/SELL signals of the last few trading days, newest first."""
    try:
        with open(os.path.join(FP_DIR, "_signals.json")) as f:
            sig = json.load(f)
    except Exception:
        return []
    out = []
    for day in sorted(sig)[-days:]:
        out += sig[day]
    return out[::-1]


def output_stock(name, src, now, today, market_closed, sent, st, lines, summary, url, zones_all=None):
    """Zones, signals and chart files for one stock."""
    frames, forming = {}, {}
    for tf, (s, minutes, years) in TIMEFRAMES.items():
        df = resample_intraday(src[s], minutes, now)
        frames[tf] = df[df.index >= now - timedelta(days=365 * years)]
        # the candle still forming right now (from 5-minute data), shown on the chart only
        part = resample_intraday(src["5"], minutes, now + timedelta(days=1))
        part = part[part.index <= now]
        if not part.empty and (frames[tf].empty or part.index[-1] > frames[tf].index[-1]):
            forming[tf] = part.iloc[[-1]]
    d = load_store(name, "D")
    tc = today_candle(src["5"], today) if not src["5"].empty else pd.DataFrame(columns=COLS)
    if market_closed and not tc.empty:
        d = pd.concat([d, tc])
    elif not tc.empty:
        forming["D"] = tc
    frames["D"] = d

    folder = os.path.join(SITE_DATA, name)
    os.makedirs(folder, exist_ok=True)
    status, last_px = [], None
    for tf, df in frames.items():
        if df is None or df.empty:
            continue
        signals, zones, events, ended = analyze_full(df)        # completed candles only
        shown = pd.concat([df, forming[tf]]) if tf in forming else df
        with open(os.path.join(folder, f"{tf}.json"), "w") as f:
            json.dump(chart_file(shown, zones, events, ended), f, separators=(",", ":"))
        if zones_all is not None:
            zones_all.setdefault(name, []).extend(
                [tf, z["kind"][0], round(float(z["bottom"]), 2), round(float(z["top"]), 2), epoch(df.index[z["created"]])]
                for z in zones if not z["touched"])
        px = float(df["close"].iloc[-1])
        last_px = px if tf == "15m" or last_px is None else last_px
        status += zone_status(px, zones, tf)
        if tf == "D" and not market_closed:
            continue  # daily signals only on a completed day
        for s in signals:
            key = f"{name}|{tf}|{s['side']}|{s['type']}|{s['bottom']:.2f}|{s['top']:.2f}|{s['time']}"
            if key in sent:
                continue
            sent.add(key)
            buy = s["side"] == "B"
            why = ("false breakout " + ("below demand" if buy else "above supply")
                   if s["type"] == "fb" else "first touch of fresh " + s["kind"])
            lines.append(f"{'🟢 BUY' if buy else '🔴 SELL'} {name} {tf}: {why} "
                         f"{s['bottom']:.2f}-{s['top']:.2f}\nclose {s['close']:.2f} | SL beyond {s['stop']:.2f}"
                         + (f"\n{url}#{quote(name)}/{tf}" if url else ""))
            st["signals"].append({"s": name, "tf": tf, "k": s["kind"][0], "y": s["type"][0],
                                  "b": round(float(s["bottom"]), 2), "t": round(float(s["top"]), 2),
                                  "sl": round(s["stop"], 2),
                                  "c": round(s["close"], 2), "at": now.strftime("%H:%M")})
    status.sort(key=lambda x: x[2] != "in")
    summary[name] = {"p": round(last_px, 2) if last_px is not None else None, "z": status[:6]}


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        err = traceback.format_exc()
        print(err, flush=True)
        try:
            os.makedirs(SITE_DATA, exist_ok=True)
            with open(os.path.join(SITE_DATA, "last_error.txt"), "w") as f:
                f.write(f"{datetime.now(IST):%d-%b %H:%M:%S} mode={os.environ.get('SCAN_MODE', 'full')}\n{err}")
            telegram(f"Zone scanner error ({os.environ.get('SCAN_MODE', 'full')}):\n{err[-900:]}")
        except Exception:
            pass
        raise
