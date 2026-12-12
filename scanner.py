"""Scans all NSE F&O stocks for demand/supply zone signals and sends them to Telegram.

Run modes:
  python scanner.py intraday   -> 15, 25, 60, 75, 125 minute charts (during market hours)
  python scanner.py daily      -> daily chart (after 15:30)
Credentials come from environment variables (GitHub Secrets).
"""
import json
import os
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pyotp
import requests
from SmartApi import SmartConnect

from zones import find_signals, resample_intraday

IST = ZoneInfo("Asia/Kolkata")
INTRADAY_TF = [15, 25, 60, 75, 125]
SCRIP_MASTER = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
STATE_FILE = "state.json"
REQ_GAP = 0.4  # seconds between API calls (Angel allows ~3/sec for candle data)


def env(name):
    v = os.environ.get(name, "").strip()
    if not v:
        sys.exit(f"Missing secret: {name}")
    return v


def telegram(text):
    token, chat = env("TG_BOT_TOKEN"), env("TG_CHAT_ID")
    for i in range(0, len(text), 3900):
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": text[i:i + 3900]}, timeout=30)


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


def load_state(today):
    try:
        with open(STATE_FILE) as f:
            st = json.load(f)
    except Exception:
        st = {}
    if st.get("date") != today:
        st = {"date": today, "sent": []}
    return st


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "intraday"
    now = datetime.now(IST).replace(tzinfo=None)
    today = now.strftime("%Y-%m-%d")
    if now.weekday() >= 5:
        print("Weekend - nothing to do")
        return

    st = load_state(today)
    sent = set(st["sent"])
    api = login()
    stocks = fno_stocks()
    lines = []

    for name, token in stocks.items():
        if mode == "daily":
            frames = {"D": candles(api, token, "ONE_DAY", 400, now)}
        else:
            df5 = candles(api, token, "FIVE_MINUTE", 45, now)
            if not df5.empty:
                df5 = df5[df5.index + timedelta(minutes=5) <= now]  # drop the forming 5-min candle
            frames = {f"{m}m": resample_intraday(df5, m, now) for m in INTRADAY_TF}

        for tf, df in frames.items():
            if df is None or df.empty:
                continue
            for s in find_signals(df):
                key = f"{name}|{tf}|{s['kind']}|{s['bottom']:.2f}|{s['top']:.2f}|{s['time']}"
                if key in sent:
                    continue
                sent.add(key)
                icon = "🟢" if s["kind"] == "demand" else "🔴"
                lines.append(f"{icon} {name} {tf}: FRESH {s['kind']} zone "
                             f"{s['bottom']:.2f}-{s['top']:.2f} | close {s['close']:.2f}")

    if lines:
        head = f"Zone signals {now:%d-%b %H:%M} ({mode})"
        telegram(head + "\n\n" + "\n".join(lines))
    print(f"{len(stocks)} stocks scanned, {len(lines)} new signals")

    st["sent"] = sorted(sent)
    with open(STATE_FILE, "w") as f:
        json.dump(st, f)


if __name__ == "__main__":
    main()
