"""Zone scanner: all NSE F&O stocks, 15/25/60/75/125 min + daily.

Each run:
- pulls 5-minute candles from Angel One and builds every timeframe from them
- finds fresh demand/supply zone touches and sends them to Telegram (once each)
- writes chart data for every stock into site/data/ for the phone chart app
Daily history is fetched once per day and kept in daily_cache.json.
Credentials come from environment variables (GitHub Secrets).
"""
import json
import os
import sys
import time
from urllib.parse import quote
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pyotp
import requests
from SmartApi import SmartConnect

from zones import analyze, resample_intraday

IST = ZoneInfo("Asia/Kolkata")
INTRADAY_TF = [15, 25, 60, 75, 125]
SCRIP_MASTER = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
STATE_FILE = "state.json"
DAILY_CACHE = "daily_cache.json"
SITE_DATA = os.path.join("site", "data")
CHART_BARS = 150   # candles per timeframe sent to the chart app
REQ_GAP = 0.4      # seconds between API calls (Angel allows ~3/sec for candle data)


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


def telegram(text):
    token, chat = env("TG_BOT_TOKEN"), env("TG_CHAT_ID")
    for i in range(0, len(text), 3900):
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": text[i:i + 3900],
                            "disable_web_page_preview": "true"}, timeout=30)


def login():
    api = SmartConnect(api_key=env("ANGEL_API_KEY"))
    totp = pyotp.TOTP(env("ANGEL_TOTP_SECRET")).now()
    res = api.generateSession(env("ANGEL_CLIENT_CODE"), env("ANGEL_PIN"), totp)
    if not res or not res.get("status"):
        telegram(f"Zone scanner: Angel One login failed - {res}")
        sys.exit("Login failed")
    return api


def fno_stocks():
    """NSE cash tokens for every stock that has futures (FUTSTK) on NFO."""
    data = requests.get(SCRIP_MASTER, timeout=120).json()
    fno = {d["name"] for d in data if d.get("exch_seg") == "NFO" and d.get("instrumenttype") == "FUTSTK"}
    out = {}
    for d in data:
        if d.get("exch_seg") == "NSE" and d.get("symbol", "").endswith("-EQ") and d.get("name") in fno:
            out[d["name"]] = d["token"]
    return dict(sorted(out.items()))


def candles(api, token, interval, days, now):
    params = {
        "exchange": "NSE",
        "symboltoken": token,
        "interval": interval,
        "fromdate": (now - timedelta(days=days)).strftime("%Y-%m-%d 09:15"),
        "todate": now.strftime("%Y-%m-%d %H:%M"),
    }
    for attempt in range(3):
        try:
            res = api.getCandleData(params)
            time.sleep(REQ_GAP)
            if res and res.get("status") and res.get("data"):
                df = pd.DataFrame(res["data"], columns=["time", "open", "high", "low", "close", "volume"])
                df["time"] = pd.to_datetime(df["time"]).dt.tz_convert(IST).dt.tz_localize(None)
                return df.set_index("time").astype(float)
            return pd.DataFrame()
        except Exception:
            time.sleep(2 + attempt * 2)
    return pd.DataFrame()


def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def daily_history(api, stocks, now, today):
    """Completed daily candles before today, fetched once per day and cached."""
    cache = load_json(DAILY_CACHE, {})
    if cache.get("date") != today:
        data = {}
        for name, token in stocks.items():
            df = candles(api, token, "ONE_DAY", 400, now)
            if not df.empty:
                df = df[df.index.normalize() < pd.Timestamp(today)]
                data[name] = [[t.strftime("%Y-%m-%d"), *map(float, r)]
                              for t, r in zip(df.index, df[["open", "high", "low", "close", "volume"]].values)]
        cache = {"date": today, "data": data}
        with open(DAILY_CACHE, "w") as f:
            json.dump(cache, f)
    out = {}
    for name, rows in cache.get("data", {}).items():
        df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
        df["time"] = pd.to_datetime(df["time"])
        out[name] = df.set_index("time")
    return out


def today_candle(df5, today):
    d = df5[df5.index.normalize() == pd.Timestamp(today)]
    if d.empty:
        return pd.DataFrame()
    return pd.DataFrame({"open": [d["open"].iloc[0]], "high": [d["high"].max()], "low": [d["low"].min()],
                         "close": [d["close"].iloc[-1]], "volume": [d["volume"].sum()]},
                        index=[pd.Timestamp(today)])


def chart_payload(df, zones, tf):
    """Last CHART_BARS candles plus the zones still alive, for the phone app."""
    df = df.iloc[-CHART_BARS:]
    if df.empty:
        return None
    fmt = "%d-%m-%y" if tf == "D" else "%d-%m %H:%M"
    out_z = []
    for z in zones:
        out_z.append({"k": z["kind"][0], "t": round(float(z["top"]), 2), "b": round(float(z["bottom"]), 2),
                      "s": z["start"].strftime(fmt) if z["start"] >= df.index[0] else df.index[0].strftime(fmt),
                      "x": bool(z["touched"])})
    return {
        "c": [[t.strftime(fmt), round(o, 2), round(h, 2), round(l, 2), round(c, 2)]
              for t, (o, h, l, c) in zip(df.index, df[["open", "high", "low", "close"]].values)],
        "z": out_z,
    }


def main():
    now = datetime.now(IST).replace(tzinfo=None)
    today = now.strftime("%Y-%m-%d")
    market_closed = now.hour * 60 + now.minute >= 15 * 60 + 30

    st = load_json(STATE_FILE, {})
    if st.get("date") != today:
        st = {"date": today, "sent": [], "signals": []}
    st.setdefault("signals", [])
    sent = set(st.get("sent", []))

    api = login()
    stocks = fno_stocks()
    daily = daily_history(api, stocks, now, today)
    os.makedirs(SITE_DATA, exist_ok=True)
    url = app_url()
    lines = []

    for name, token in stocks.items():
        df5 = candles(api, token, "FIVE_MINUTE", 45, now)
        if not df5.empty:
            df5 = df5[df5.index + timedelta(minutes=5) <= now]  # drop the forming 5-min candle
        frames = {f"{m}m": resample_intraday(df5, m, now) for m in INTRADAY_TF}
        d = daily.get(name, pd.DataFrame())
        if market_closed and not df5.empty:
            d = pd.concat([d, today_candle(df5, today)])
        frames["D"] = d

        payload = {"s": name, "u": now.strftime("%d-%b %H:%M"), "tf": {}}
        for tf, df in frames.items():
            if df is None or df.empty:
                continue
            signals, zones = analyze(df)
            for z in zones:
                z["start"] = df.index[z["created"]]
            p = chart_payload(df, zones, tf)
            if p:
                payload["tf"][tf] = p
            if tf == "D" and not market_closed:
                continue  # daily signals only on a completed day
            for s in signals:
                key = f"{name}|{tf}|{s['kind']}|{s['bottom']:.2f}|{s['top']:.2f}|{s['time']}"
                if key in sent:
                    continue
                sent.add(key)
                icon = "🟢" if s["kind"] == "demand" else "🔴"
                lines.append(f"{icon} {name} {tf}: FRESH {s['kind']} zone "
                             f"{s['bottom']:.2f}-{s['top']:.2f} | close {s['close']:.2f}"
                             + (f"\n{url}#{quote(name)}/{tf}" if url else ""))
                st["signals"].append({"s": name, "tf": tf, "k": s["kind"][0],
                                      "b": round(float(s["bottom"]), 2), "t": round(float(s["top"]), 2),
                                      "c": round(s["close"], 2), "at": now.strftime("%H:%M")})
        with open(os.path.join(SITE_DATA, f"{name}.json"), "w") as f:
            json.dump(payload, f, separators=(",", ":"))

    if lines:
        telegram(f"Zone signals {now:%d-%b %H:%M}\n\n" + "\n\n".join(lines))
    with open(os.path.join(SITE_DATA, "index.json"), "w") as f:
        json.dump({"u": now.strftime("%d-%b-%Y %H:%M"), "stocks": list(stocks),
                   "signals": st["signals"][::-1]}, f, separators=(",", ":"))
    print(f"{len(stocks)} stocks scanned, {len(lines)} new signals")

    st["sent"] = sorted(sent)
    with open(STATE_FILE, "w") as f:
        json.dump(st, f)


if __name__ == "__main__":
    main()
